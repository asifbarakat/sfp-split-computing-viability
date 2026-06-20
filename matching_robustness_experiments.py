#!/usr/bin/env python3
"""Matching robustness + entropy coding on COCO val2017 (n=500): zstd payload reduction,
greedy-vs-Hungarian behavioral fidelity, and the percentile-adaptive threshold."""

from __future__ import annotations

import argparse
import random
import time
import os
from pathlib import Path

import numpy as np
import torch
import zstandard as zstd
import zlib
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

from output_logger import ResultLogger

LAYERS = [4, 6, 9]
TAU = 0.05
CONF = 0.25
IOU_THR = 0.5
ADAPTIVE_PCT = 7.0            # P7 -> ~7% pruned, matching the deployed tau=0.05 sparsity
ZSTD_FAST, ZSTD_MAX = 3, 19   # deployable fast level + max-ratio level
CANONICAL_DENSE_KB = 700.0    # the 640x640 worst-case dense INT8 payload used in the paper
VAL_DIR = Path(os.environ.get("COCO_VAL_DIR", "datasets/coco/images/val2017"))


# ----------------------------------------------------------------------------- #
# Deployed operators (mirror validate_coco_val2017.py)
# ----------------------------------------------------------------------------- #
def extract_sfp(model, img_path):
    tensors, hooks = {}, []
    for lid in LAYERS:
        def mk(l):
            def hook(m, i, o):
                tensors[l] = o.clone().detach()
            return hook
        hooks.append(model.model.model[lid].register_forward_hook(mk(lid)))
    results = model(img_path, verbose=False, conf=CONF)
    for h in hooks:
        h.remove()
    return tensors, results


def quantize_uint8(t):
    """Per-tensor min-max uint8. Returns (dequantized_for_inject, quantized_codes)."""
    zero = (t == 0)
    mn, mx = t.min().item(), t.max().item()
    scale = (mx - mn) / 255.0 if mx != mn else 1.0
    q = torch.round((t - mn) / scale).clamp(0, 255).to(torch.uint8)
    deq = q.float() * scale + mn
    deq[zero] = 0.0
    return deq, q


def threshold_abs(t, tau):
    return torch.where(t.abs() < tau, torch.zeros_like(t), t)


def threshold_percentile(t, pct):
    """Zero the lowest-magnitude pct% of activations via np.partition (O(n) quickselect)."""
    a = t.abs().flatten().numpy()
    k = int(pct / 100.0 * a.size)
    thr = np.partition(a, k)[k]            # k-th smallest |activation| via quickselect
    return torch.where(t.abs() < thr, torch.zeros_like(t), t)


def inject_and_detect(model, sfp, img_path):
    hooks = []
    for lid in LAYERS:
        def mk(l, ten):
            def hook(m, i, o):
                return ten
            return hook
        hooks.append(model.model.model[lid].register_forward_hook(mk(lid, sfp[lid])))
    results = model(img_path, verbose=False, conf=CONF)
    for h in hooks:
        h.remove()
    return results


# ----------------------------------------------------------------------------- #
# Fidelity (greedy and Hungarian variants of the same 0.4/0.4/0.2 composite)
# ----------------------------------------------------------------------------- #
def iou(b1, b2):
    xa, ya = max(b1[0], b2[0]), max(b1[1], b2[1])
    xb, yb = min(b1[2], b2[2]), min(b1[3], b2[3])
    iw, ih = max(0.0, xb - xa), max(0.0, yb - ya)
    inter = iw * ih
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    u = a1 + a2 - inter
    return inter / u if u > 0 else 0.0


def _unpack(boxes):
    n = len(boxes)
    if n == 0:
        return 0, np.empty((0, 4)), np.empty(0), np.empty(0)
    return (n, boxes.xyxy.cpu().numpy(), boxes.cls.cpu().numpy(),
            boxes.conf.cpu().numpy())


def fidelity(base, pipe, mode="greedy"):
    nb, bx, bc, bf = _unpack(base[0].boxes)
    npp, px, pc, pf = _unpack(pipe[0].boxes)
    if nb == 0:
        return 1.0 if npp == 0 else 0.5
    count_ratio = min(npp, nb) / nb

    pairs = []
    if npp > 0:
        if mode == "greedy":
            used = set()
            for i in range(nb):
                best_iou, best_j = 0.0, -1
                for j in range(npp):
                    if j in used or bc[i] != pc[j]:
                        continue
                    v = iou(bx[i], px[j])
                    if v > best_iou:
                        best_iou, best_j = v, j
                if best_iou >= IOU_THR and best_j >= 0:
                    used.add(best_j)
                    pairs.append((i, best_j))
        else:  # hungarian (optimal assignment maximizing total IoU, same-class only)
            M = np.zeros((nb, npp))
            for i in range(nb):
                for j in range(npp):
                    M[i, j] = iou(bx[i], px[j]) if bc[i] == pc[j] else 0.0
            ri, cj = linear_sum_assignment(-M)
            pairs = [(i, j) for i, j in zip(ri, cj) if M[i, j] >= IOU_THR]

    match_ratio = len(pairs) / nb
    conf_deltas = [abs(bf[i] - pf[j]) for i, j in pairs]
    conf_score = max(0.0, 1.0 - (np.mean(conf_deltas) * 10 if conf_deltas else 0.0))
    return 0.4 * count_ratio + 0.4 * match_ratio + 0.2 * conf_score


# ----------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=500)
    args = ap.parse_args()

    random.seed(42)
    torch.manual_seed(42)
    imgs = sorted(str(p) for p in VAL_DIR.glob("*.jpg"))
    if not imgs:
        raise SystemExit(f"No images in {VAL_DIR}")
    imgs = random.Random(42).sample(imgs, min(args.limit, len(imgs)))
    n = len(imgs)

    log = ResultLogger("matching_robustness_experiments")
    log.log(f"n={n}  tau={TAU}  adaptive=P{ADAPTIVE_PCT:.0f}  zstd_levels={ZSTD_FAST},{ZSTD_MAX}")
    model = YOLO("yolov8n.pt")
    c_fast = zstd.ZstdCompressor(level=ZSTD_FAST)
    c_max = zstd.ZstdCompressor(level=ZSTD_MAX)

    dense_kb, z_fast, z_max, zlib_tau, z_max_zero, enc_fast_ms = [], [], [], [], [], []
    fid_greedy, fid_hung = [], []
    fid_adaptive, pct_ms = [], []

    t0 = time.time()
    for k, img in enumerate(imgs):
        raw, base = extract_sfp(model, img)

        # ---- C1: dense INT8 payload + lossless entropy coding (tau=0.05) ----
        buf = bytearray()
        for l in LAYERS:
            _, q = quantize_uint8(threshold_abs(raw[l], TAU))
            buf += q.cpu().numpy().tobytes()
        buf = bytes(buf)
        dense_kb.append(len(buf) / 1024.0)
        s = time.perf_counter(); cf = c_fast.compress(buf); enc_fast_ms.append((time.perf_counter() - s) * 1000)
        z_fast.append(len(cf) / 1024.0)
        z_max.append(len(c_max.compress(buf)) / 1024.0)
        zlib_tau.append(len(zlib.compress(buf, 6)) / 1024.0)
        # tau=0 (no sparsity) -> isolate the byte saving the sparsity stage now buys
        buf0 = bytearray()
        for l in LAYERS:
            _, q0 = quantize_uint8(raw[l])
            buf0 += q0.cpu().numpy().tobytes()
        z_max_zero.append(len(c_max.compress(bytes(buf0))) / 1024.0)

        # ---- deployed pipeline detections (tau=0.05) for fidelity ----
        sfp_dep = {l: quantize_uint8(threshold_abs(raw[l], TAU))[0] for l in LAYERS}
        pipe = inject_and_detect(model, sfp_dep, img)
        fid_greedy.append(fidelity(base, pipe, "greedy"))
        fid_hung.append(fidelity(base, pipe, "hungarian"))

        # ---- C3: percentile-adaptive threshold ----
        sfp_ad = {}
        tcost = 0.0
        for l in LAYERS:
            t = raw[l].cpu()
            s = time.perf_counter()
            thr_t = threshold_percentile(t, ADAPTIVE_PCT)
            tcost += (time.perf_counter() - s) * 1000.0
            sfp_ad[l] = quantize_uint8(thr_t)[0].to(raw[l].device)
        pct_ms.append(tcost)
        pipe_ad = inject_and_detect(model, sfp_ad, img)
        fid_adaptive.append(fidelity(base, pipe_ad, "greedy"))

        if (k + 1) % 50 == 0:
            log.log(f"  {k+1}/{n}  dense={np.mean(dense_kb):.0f}KB zstd19={np.mean(z_max):.0f}KB  "
                    f"greedy={np.mean(fid_greedy)*100:.2f}%  hung={np.mean(fid_hung)*100:.2f}%")

    def stat(a):
        return {"mean": float(np.mean(a)), "std": float(np.std(a))}

    res = {
        "n_images": n, "seed": 42, "tau": TAU,
        "entropy_coding": {
            "dense_int8_kb": stat(dense_kb),
            "zstd_fast_tau05_kb": stat(z_fast),
            "zstd_max_tau05_kb": stat(z_max),
            "zlib6_tau05_kb": stat(zlib_tau),
            "zstd_max_tau0_kb": stat(z_max_zero),
            "zstd_fast_encode_ms_desktop": stat(enc_fast_ms),
            "zstd_levels": {"fast": ZSTD_FAST, "max": ZSTD_MAX},
            "zstd_max_reduction_pct_vs_dense": round(100 * (1 - np.mean(z_max) / np.mean(dense_kb)), 1),
            "zstd_fast_reduction_pct_vs_dense": round(100 * (1 - np.mean(z_fast) / np.mean(dense_kb)), 1),
            "sparsity_byte_saving_pct": round(100 * (1 - np.mean(z_max) / np.mean(z_max_zero)), 1),
            "canonical_700kb_zstd_max_kb": round(CANONICAL_DENSE_KB * np.mean(z_max) / np.mean(dense_kb), 0),
            "canonical_700kb_zstd_fast_kb": round(CANONICAL_DENSE_KB * np.mean(z_fast) / np.mean(dense_kb), 0),
        },
        "matching": {
            "greedy_fidelity_pct": round(np.mean(fid_greedy) * 100, 2),
            "hungarian_fidelity_pct": round(np.mean(fid_hung) * 100, 2),
            "delta_pts": round((np.mean(fid_hung) - np.mean(fid_greedy)) * 100, 3),
        },
        "adaptive_threshold": {
            "percentile": ADAPTIVE_PCT,
            "fidelity_pct": round(np.mean(fid_adaptive) * 100, 2),
            "deployed_static_fidelity_pct": round(np.mean(fid_greedy) * 100, 2),
            "percentile_cost_ms_desktop": stat(pct_ms),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    for k, v in res.items():
        log.log(f"{k}: {v}")
    log.save_json(res)
    log.finalize()


if __name__ == "__main__":
    main()
