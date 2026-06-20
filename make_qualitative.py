#!/usr/bin/env python3
"""Figure: baseline vs SFP-compressed detections on COCO (low/median/high fidelity)."""
from __future__ import annotations
import random
import os
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO

LAYERS, TAU, CONF, IOU = [4, 6, 9], 0.05, 0.25, 0.5
VAL = Path(os.environ.get("COCO_VAL_DIR", "datasets/coco/images/val2017"))


def quant(t):
    z = (t == 0); mn, mx = t.min().item(), t.max().item()
    s = (mx - mn) / 255.0 if mx != mn else 1.0
    q = torch.round((t - mn) / s).clamp(0, 255).to(torch.uint8)
    d = q.float() * s + mn; d[z] = 0.0
    return d


def thr(t, tau): return torch.where(t.abs() < tau, torch.zeros_like(t), t)


def extract(model, arr):
    f, hs = {}, []
    for l in LAYERS:
        hs.append(model.model.model[l].register_forward_hook(
            (lambda L: (lambda m, i, o: f.__setitem__(L, o.clone().detach())))(l)))
    r = model(arr, verbose=False, conf=CONF)
    for h in hs: h.remove()
    return f, r


def inject(model, sfp, arr):
    hs = []
    for l in LAYERS:
        hs.append(model.model.model[l].register_forward_hook(
            (lambda t: (lambda m, i, o: t))(sfp[l])))
    r = model(arr, verbose=False, conf=CONF)
    for h in hs: h.remove()
    return r


def iou(b1, b2):
    xa, ya = max(b1[0], b2[0]), max(b1[1], b2[1]); xb, yb = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0., xb - xa) * max(0., yb - ya)
    u = (b1[2]-b1[0])*(b1[3]-b1[1]) + (b2[2]-b2[0])*(b2[3]-b2[1]) - inter
    return inter / u if u > 0 else 0.0


def fidelity(b, p):
    bb, pb = b[0].boxes, p[0].boxes
    nb = len(bb)
    if nb == 0: return 1.0 if len(pb) == 0 else 0.5
    bx, bc, bf = bb.xyxy.cpu().numpy(), bb.cls.cpu().numpy(), bb.conf.cpu().numpy()
    npp = len(pb); cr = min(npp, nb) / nb; used, m, dc = set(), 0, []
    if npp:
        px, pc, pf = pb.xyxy.cpu().numpy(), pb.cls.cpu().numpy(), pb.conf.cpu().numpy()
        for i in range(nb):
            bi, bj = 0., -1
            for j in range(npp):
                if j in used or bc[i] != pc[j]: continue
                v = iou(bx[i], px[j])
                if v > bi: bi, bj = v, j
            if bi >= IOU and bj >= 0: used.add(bj); m += 1; dc.append(abs(bf[i]-pf[bj]))
    return 0.4*cr + 0.4*(m/nb) + 0.2*max(0., 1 - (np.mean(dc) if dc else 0)*10)


def main():
    random.seed(42); torch.manual_seed(42)
    model = YOLO("yolov8n.pt")
    imgs = random.Random(42).sample(sorted(str(p) for p in VAL.glob("*.jpg")), 300)
    scored = []
    for k, p in enumerate(imgs):
        arr = cv2.resize(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB), (640, 640))
        f, base = extract(model, arr)
        sfp = {l: quant(thr(f[l], TAU)) for l in LAYERS}
        pipe = inject(model, sfp, arr)
        fid = fidelity(base, pipe)
        if len(base[0].boxes) >= 2:        # need a few objects to be visually meaningful
            scored.append((fid, p))
        if (k + 1) % 100 == 0:
            print(f"scanned {k+1}/300")
    scored.sort()
    picks = [scored[0], scored[len(scored)//2], scored[-1]]   # worst, median, best
    labels = ["lowest", "median", "high"]

    rows = []
    for (fid, p), lab in zip(picks, labels):
        arr = cv2.resize(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB), (640, 640))
        f, base = extract(model, arr)
        sfp = {l: quant(thr(f[l], TAU)) for l in LAYERS}
        pipe = inject(model, sfp, arr)
        bimg = base[0].plot()          # BGR annotated
        pimg = pipe[0].plot()
        # label band
        band = np.full((28, bimg.shape[1] * 2 + 8, 3), 255, np.uint8)
        cv2.putText(band, f"{lab} fidelity = {fid*100:.1f}%   (baseline | SFP-compressed)",
                    (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        pair = np.concatenate([bimg, np.full((640, 8, 3), 255, np.uint8), pimg], 1)
        rows.append(np.concatenate([band, pair], 0))
        print(f"[{lab}] {Path(p).name} fidelity={fid*100:.1f}%")
    panel = np.concatenate(rows, 0)
    out = Path("paper/figures/fig_qualitative.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), panel)
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
