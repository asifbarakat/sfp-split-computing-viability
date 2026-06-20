#!/usr/bin/env python3
"""End-to-end SFP pipeline on YOLO11n (SFP layers 4/6/10), static and percentile-adaptive
thresholds, behavioral fidelity."""
from __future__ import annotations
import argparse, random
import os
from pathlib import Path
import numpy as np
import torch
from ultralytics import YOLO
from output_logger import ResultLogger

TAU, CONF, IOU_THR, ADAPT_PCT = 0.05, 0.25, 0.5, 7.0
VAL_DIR = Path(os.environ.get("COCO_VAL_DIR", "datasets/coco/images/val2017"))


def extract(model, img, layers):
    feats, hs = {}, []
    for l in layers:
        def mk(L):
            def h(m, i, o): feats[L] = o.clone().detach()
            return h
        hs.append(model.model.model[l].register_forward_hook(mk(l)))
    res = model(img, verbose=False, conf=CONF)
    for h in hs: h.remove()
    return feats, res


def quant_uint8(t):
    zero = (t == 0); mn, mx = t.min().item(), t.max().item()
    scale = (mx - mn) / 255.0 if mx != mn else 1.0
    q = torch.round((t - mn) / scale).clamp(0, 255).to(torch.uint8)
    deq = q.float() * scale + mn; deq[zero] = 0.0
    return deq


def thr_abs(t, tau): return torch.where(t.abs() < tau, torch.zeros_like(t), t)


def thr_pct(t, pct):
    a = t.abs().flatten().cpu().numpy(); k = int(pct / 100.0 * a.size)
    thr = float(np.partition(a, k)[k])
    return torch.where(t.abs() < thr, torch.zeros_like(t), t)


def inject(model, sfp, img, layers):
    hs = []
    for l in layers:
        def mk(L, t):
            def h(m, i, o): return t
            return h
        hs.append(model.model.model[l].register_forward_hook(mk(l, sfp[l])))
    res = model(img, verbose=False, conf=CONF)
    for h in hs: h.remove()
    return res


def iou(b1, b2):
    xa, ya = max(b1[0], b2[0]), max(b1[1], b2[1])
    xb, yb = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0., xb - xa) * max(0., yb - ya)
    u = (b1[2]-b1[0])*(b1[3]-b1[1]) + (b2[2]-b2[0])*(b2[3]-b2[1]) - inter
    return inter / u if u > 0 else 0.0


def fidelity(base, pipe):
    bb, pb = base[0].boxes, pipe[0].boxes
    nb = len(bb)
    if nb == 0: return 1.0 if len(pb) == 0 else 0.5
    bx, bc, bf = bb.xyxy.cpu().numpy(), bb.cls.cpu().numpy(), bb.conf.cpu().numpy()
    npp = len(pb)
    cr = min(npp, nb) / nb
    used, m, dcf = set(), 0, []
    if npp:
        px, pc, pf = pb.xyxy.cpu().numpy(), pb.cls.cpu().numpy(), pb.conf.cpu().numpy()
        for i in range(nb):
            bi, bj = 0.0, -1
            for j in range(npp):
                if j in used or bc[i] != pc[j]: continue
                v = iou(bx[i], px[j])
                if v > bi: bi, bj = v, j
            if bi >= IOU_THR and bj >= 0:
                used.add(bj); m += 1; dcf.append(abs(bf[i] - pf[bj]))
    mr = m / nb
    cs = max(0.0, 1.0 - (np.mean(dcf) if dcf else 0.0) * 10)
    return 0.4 * cr + 0.4 * mr + 0.2 * cs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--layers", default="4,6,10")
    args = ap.parse_args()
    layers = [int(x) for x in args.layers.split(",")]

    random.seed(42); torch.manual_seed(42)
    imgs = sorted(str(p) for p in VAL_DIR.glob("*.jpg"))
    imgs = random.Random(42).sample(imgs, min(args.limit, len(imgs)))
    log = ResultLogger("eval_yolo11n_pipeline")
    log.log(f"weights={args.weights} layers={layers} n={len(imgs)} tau={TAU}")
    model = YOLO(args.weights)

    fs, fa = [], []
    for k, img in enumerate(imgs):
        raw, base = extract(model, img, layers)
        sfp_s = {l: quant_uint8(thr_abs(raw[l], TAU)) for l in layers}
        fs.append(fidelity(base, inject(model, sfp_s, img, layers)))
        sfp_a = {l: quant_uint8(thr_pct(raw[l], ADAPT_PCT)) for l in layers}
        fa.append(fidelity(base, inject(model, sfp_a, img, layers)))
        if (k + 1) % 50 == 0:
            log.log(f"  {k+1}/{len(imgs)} static={np.mean(fs)*100:.2f}% adaptive={np.mean(fa)*100:.2f}%")

    res = {"weights": args.weights, "layers": layers, "n_images": len(imgs), "tau": TAU,
           "static_fidelity_pct": round(float(np.mean(fs)) * 100, 2),
           "static_fidelity_std": round(float(np.std(fs)) * 100, 2),
           "adaptive_fidelity_pct": round(float(np.mean(fa)) * 100, 2)}
    for k, v in res.items(): log.log(f"{k}: {v}")
    log.save_json(res); log.finalize()


if __name__ == "__main__":
    main()
