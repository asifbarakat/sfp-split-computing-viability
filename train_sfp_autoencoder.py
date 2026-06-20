#!/usr/bin/env python3
"""
train_sfp_autoencoder.py -- Learned-compression baseline for the rate-distortion Pareto.

Trains lightweight conv encoder-decoders (sfp_autoencoder.py) on YOLOv8n SFP features and
measures, for each (depth, ratio) rate point:
  * payload  KB  -- INT8 bottleneck size (what the edge would transmit)
  * fidelity %   -- behavioral fidelity of detections decoded->injected->neck/head vs the
                    uncompressed baseline (same IoU/40-40-20 metric as the rest of the paper)

It also scores, on the SAME eval images for a fair comparison:
  * the zero-parameter SFP point (sparsity tau=0.05 + INT8, full channels, 700 KB)
  * a JPEG curve (pixel-space, several qualities)

Training uses: per-channel feature normalization, quantization-aware bottleneck (INT8
straight-through), joint 3-layer feature-MSE, cosine LR. Desktop GPU task. Output JSON.

    python train_sfp_autoencoder.py            # full run
    python train_sfp_autoencoder.py --smoke    # tiny fast run to validate the pipeline
"""

from __future__ import annotations

import argparse
import glob
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

from output_logger import ResultLogger
from sfp_autoencoder import (LAYERS, DEPTHS, RATIOS, build_codecs,
                             payload_bytes, encoder_param_bytes, SFP_INT8_PAYLOAD_KB)

TAU = 0.05
CONF = 0.25
IOU = 0.5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------- #
# compression + fidelity helpers
# --------------------------------------------------------------------------- #
def quant_dequant(t):
    mn, mx = t.amin(), t.amax()
    scale = torch.clamp((mx - mn) / 255.0, min=1e-8)
    q = torch.round((t - mn) / scale).clamp(0, 255)
    return q * scale + mn


def qat(t):
    """INT8 round trip with straight-through gradient."""
    return t + (quant_dequant(t) - t).detach()


def apply_sparsity(t, tau=TAU):
    return torch.where(t.abs() < tau, torch.zeros_like(t), t)


def compute_iou(b1, b2):
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    u = a1 + a2 - inter
    return inter / u if u > 0 else 0.0


def compute_fidelity(base, pipe):
    nb, npp = len(base["xyxy"]), len(pipe["xyxy"])
    if nb == 0:
        return 1.0 if npp == 0 else 0.5
    count_ratio = min(npp, nb) / nb
    used, matched, dconf = set(), 0, []
    for i in range(nb):
        best_iou, best_j = 0.0, -1
        for j in range(npp):
            if j in used or base["cls"][i] != pipe["cls"][j]:
                continue
            iou = compute_iou(base["xyxy"][i], pipe["xyxy"][j])
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_iou >= IOU and best_j >= 0:
            matched += 1
            used.add(best_j)
            dconf.append(abs(base["conf"][i] - pipe["conf"][best_j]))
    match_ratio = matched / nb
    conf_score = max(0.0, 1.0 - (np.mean(dconf) if dconf else 0.0) * 10)
    return 0.4 * count_ratio + 0.4 * match_ratio + 0.2 * conf_score


def boxes_to_dict(b):
    return {"xyxy": b.xyxy.cpu().numpy(), "cls": b.cls.cpu().numpy(), "conf": b.conf.cpu().numpy()}


# --------------------------------------------------------------------------- #
# SFP capture + injection
# --------------------------------------------------------------------------- #
def run_capture(model, img):
    feats = {}

    def mk(l):
        def h(m, i, o):
            feats[l] = o.detach()
        return h

    hs = [model.model.model[l].register_forward_hook(mk(l)) for l in LAYERS]
    res = model(img, verbose=False, conf=CONF)
    for h in hs:
        h.remove()
    return feats, boxes_to_dict(res[0].boxes)


def inject_detect(model, rec):
    def mk(t):
        def h(m, i, o):
            return t.to(o.device).float()
        return h

    hs = [model.model.model[l].register_forward_hook(mk(rec[l])) for l in LAYERS]
    res = model(torch.zeros(1, 3, 640, 640, device=DEVICE), verbose=False, conf=CONF)
    for h in hs:
        h.remove()
    return boxes_to_dict(res[0].boxes)


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def locate_val_images():
    from ultralytics.data.utils import check_det_dataset
    info = check_det_dataset("coco.yaml")
    vp = Path(info.get("val", ""))
    paths = []
    if vp.is_file() and vp.suffix == ".txt":
        d = vp.parent
        for line in vp.read_text().strip().splitlines():
            p = d / line.replace("./", "")
            if p.exists():
                paths.append(str(p))
    if not paths:
        paths = glob.glob(str(vp.parent / "images" / "val2017" / "*.jpg"))
    paths.sort()
    return paths


def load_img(path):
    bgr = cv2.imread(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rz = cv2.resize(rgb, (640, 640))
    ten = torch.from_numpy(rz).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    return bgr, rz, ten.to(DEVICE)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-train", type=int, default=600)
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--weights", default="yolov8n.pt")
    args = ap.parse_args()
    if args.smoke:
        args.n_train, args.n_eval, args.epochs = 40, 24, 4
    depths = [1, 2] if args.smoke else DEPTHS
    ratios = [0.25] if args.smoke else RATIOS
    jpeg_qualities = [30] if args.smoke else [50, 30, 15]

    torch.manual_seed(42); np.random.seed(42)
    from ultralytics import YOLO
    logger = ResultLogger("train_sfp_autoencoder")
    logger.log(f"device={DEVICE} n_train={args.n_train} n_eval={args.n_eval} "
               f"epochs={args.epochs} (norm + QAT + cosine LR)")
    model = YOLO(args.weights)
    model.model.to(DEVICE).eval()

    paths = locate_val_images()
    if len(paths) < args.n_train + args.n_eval:
        sys.exit(f"need {args.n_train+args.n_eval} images, found {len(paths)}")
    train_paths, eval_paths = paths[:args.n_train], paths[-args.n_eval:]

    logger.log("extracting training SFP features ...")
    tf = {l: [] for l in LAYERS}
    with torch.no_grad():
        for p in train_paths:
            _, _, ten = load_img(p)
            feats, _ = run_capture(model, ten)
            for l in LAYERS:
                tf[l].append(feats[l].cpu())
    train_stacks = {l: torch.cat(tf[l], 0) for l in LAYERS}
    del tf
    # per-channel normalization stats (computed on train)
    norm = {}
    for l in LAYERS:
        s = train_stacks[l]
        norm[l] = (s.mean(dim=(0, 2, 3), keepdim=True).to(DEVICE),
                   s.std(dim=(0, 2, 3), keepdim=True).clamp(min=1e-6).to(DEVICE))

    def normf(l, x):
        return (x - norm[l][0]) / norm[l][1]

    def denormf(l, x):
        return x * norm[l][1] + norm[l][0]

    logger.log("extracting eval baseline + features ...")
    eval_feats, eval_base, eval_imgs = [], [], []
    with torch.no_grad():
        for p in eval_paths:
            _, rz, ten = load_img(p)
            feats, base = run_capture(model, ten)
            eval_feats.append({l: feats[l] for l in LAYERS})
            eval_base.append(base)
            eval_imgs.append(rz)

    def eval_fidelity(transform):
        fids = []
        with torch.no_grad():
            for feats, base in zip(eval_feats, eval_base):
                pipe = inject_detect(model, transform(feats))
                fids.append(compute_fidelity(base, pipe))
        return float(np.mean(fids)) * 100, float(np.std(fids)) * 100

    results = {"device": DEVICE, "n_train": args.n_train, "n_eval": args.n_eval,
               "epochs": args.epochs, "tau": TAU, "conf": CONF,
               "sfp_int8_payload_kb": round(SFP_INT8_PAYLOAD_KB, 1),
               "learned": [], "sfp_point": None, "jpeg_curve": []}

    # zero-parameter SFP point
    def sfp_t(feats):
        return {l: quant_dequant(apply_sparsity(feats[l].float())) for l in LAYERS}
    fmean, fstd = eval_fidelity(sfp_t)
    results["sfp_point"] = {"payload_kb": round(SFP_INT8_PAYLOAD_KB, 1),
                            "fidelity_pct": round(fmean, 2), "fidelity_std": round(fstd, 2),
                            "enc_ram_kb": 0.0}
    logger.log(f"[SFP zero-param] payload={SFP_INT8_PAYLOAD_KB:.0f}KB fidelity={fmean:.2f}%")

    # learned codecs
    n = train_stacks[LAYERS[0]].shape[0]
    for depth in depths:
        for ratio in ratios:
            codecs = build_codecs(depth, ratio)
            for c in codecs.values():
                c.to(DEVICE).train()
            params = [p for c in codecs.values() for p in c.parameters()]
            opt = torch.optim.Adam(params, lr=2e-3)
            t0 = time.time()
            for ep in range(args.epochs):
                lr = 2e-3 * 0.5 * (1 + math.cos(math.pi * ep / args.epochs))
                for g in opt.param_groups:
                    g["lr"] = lr
                idx = torch.randperm(n)
                for s in range(0, n, args.bs):
                    bidx = idx[s:s + args.bs]
                    loss = 0.0
                    for l in LAYERS:
                        x = normf(l, train_stacks[l][bidx].to(DEVICE))
                        z = qat(codecs[l].encode(x))
                        loss = loss + nn.functional.mse_loss(codecs[l].decode(z), x)
                    opt.zero_grad(); loss.backward(); opt.step()
            for c in codecs.values():
                c.eval()

            def ae_t(feats, codecs=codecs):
                rec = {}
                for l in LAYERS:
                    x = normf(l, feats[l].float())
                    z = quant_dequant(codecs[l].encode(x))
                    rec[l] = denormf(l, codecs[l].decode(z))
                return rec

            fmean, fstd = eval_fidelity(ae_t)
            entry = {"depth": depth, "ratio": ratio,
                     "payload_kb": round(payload_bytes(ratio) / 1024, 1),
                     "enc_ram_kb": round(encoder_param_bytes(depth, ratio) / 1024, 1),
                     "fidelity_pct": round(fmean, 2), "fidelity_std": round(fstd, 2),
                     "train_s": round(time.time() - t0, 1)}
            results["learned"].append(entry)
            logger.log(f"[AE d{depth} r{ratio}] payload={entry['payload_kb']}KB "
                       f"RAM={entry['enc_ram_kb']}KB fidelity={entry['fidelity_pct']}%")

    # JPEG curve (same eval set)
    for q in jpeg_qualities:
        sizes, fids = [], []
        with torch.no_grad():
            for rz, base in zip(eval_imgs, eval_base):
                bgr = cv2.cvtColor(rz, cv2.COLOR_RGB2BGR)
                ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
                sizes.append(len(buf) / 1024)
                dec = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                ten = torch.from_numpy(dec).permute(2, 0, 1).float().unsqueeze(0).to(DEVICE) / 255.0
                pipe = boxes_to_dict(model(ten, verbose=False, conf=CONF)[0].boxes)
                fids.append(compute_fidelity(base, pipe))
        results["jpeg_curve"].append({"quality": q, "payload_kb": round(float(np.mean(sizes)), 1),
                                      "fidelity_pct": round(float(np.mean(fids)) * 100, 2)})
        logger.log(f"[JPEG q{q}] payload={np.mean(sizes):.1f}KB fidelity={np.mean(fids)*100:.2f}%")

    for k, v in results.items():
        logger.set_result(k, v)
    logger.finalize()


if __name__ == "__main__":
    main()
