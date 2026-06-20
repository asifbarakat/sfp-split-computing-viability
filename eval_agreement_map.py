#!/usr/bin/env python3
"""Agreement mAP: the standard COCO evaluator run with the uncompressed detector's outputs
as ground truth and the SFP-compressed pipeline's outputs as predictions."""

from __future__ import annotations

import argparse
import random
import os
from pathlib import Path

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO

from output_logger import ResultLogger

LAYERS = [4, 6, 9]
TAU = 0.05
CONF = 0.001                  # standard COCO protocol
VAL_DIR = Path(os.environ.get("COCO_VAL_DIR", "datasets/coco/images/val2017"))


def pipeline_hook(m, i, o):
    """Deployed zero-parameter pipeline: sparsity(tau) -> per-tensor min-max INT8 round trip."""
    t = o
    sparse = torch.where(t.abs() < TAU, torch.zeros_like(t), t)
    zero = sparse == 0
    mn, mx = sparse.min(), sparse.max()
    scale = torch.clamp((mx - mn) / 255.0, min=1e-8)
    q = torch.round((sparse - mn) / scale).clamp(0, 255)
    deq = q * scale + mn
    deq[zero] = 0.0
    return deq


def detect(model, img, hook=None):
    handles = []
    if hook:
        for l in LAYERS:
            handles.append(model.model.model[l].register_forward_hook(hook))
    try:
        r = model(img, verbose=False, conf=CONF)[0].boxes
    finally:
        for h in handles:
            h.remove()
    if len(r) == 0:
        return np.empty((0, 4)), np.empty(0), np.empty(0)
    return r.xyxy.cpu().numpy(), r.conf.cpu().numpy(), r.cls.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=500)
    args = ap.parse_args()

    torch.manual_seed(42)
    imgs = sorted(str(p) for p in VAL_DIR.glob("*.jpg"))
    imgs = random.Random(42).sample(imgs, min(args.limit, len(imgs)))
    n = len(imgs)

    log = ResultLogger("eval_agreement_map")
    log.log(f"agreement-mAP: baseline-as-GT vs pipeline-as-DT | n={n} conf={CONF} tau={TAU}")
    model = YOLO("yolov8n.pt")

    images, anns, dets = [], [], []
    ann_id = 1
    for img_id, img in enumerate(imgs):
        images.append({"id": img_id})
        bx, _, bc = detect(model, img)                       # baseline -> GT
        for box, c in zip(bx, bc):
            w, h = float(box[2] - box[0]), float(box[3] - box[1])
            anns.append({"id": ann_id, "image_id": img_id, "category_id": int(c),
                         "bbox": [float(box[0]), float(box[1]), w, h],
                         "area": w * h, "iscrowd": 0})
            ann_id += 1
        px, pf, pc = detect(model, img, hook=pipeline_hook)  # pipeline -> DT
        for box, c, s in zip(px, pc, pf):
            w, h = float(box[2] - box[0]), float(box[3] - box[1])
            dets.append({"image_id": img_id, "category_id": int(c),
                         "bbox": [float(box[0]), float(box[1]), w, h], "score": float(s)})
        if (img_id + 1) % 50 == 0:
            log.log(f"  {img_id+1}/{n}  (GT anns={len(anns)}, DT dets={len(dets)})")

    cats = [{"id": c, "name": str(c)} for c in range(80)]
    gt = COCO()
    gt.dataset = {"images": images, "annotations": anns, "categories": cats}
    gt.createIndex()
    dt = gt.loadRes(dets) if dets else gt
    E = COCOeval(gt, dt, "bbox")
    E.params.imgIds = [im["id"] for im in images]
    E.evaluate(); E.accumulate(); E.summarize()

    agreement_map50 = float(E.stats[1])      # AP @ IoU=0.50
    agreement_map5095 = float(E.stats[0])    # AP @ IoU=0.50:0.95
    res = {
        "n_images": n, "seed": 42, "conf": CONF, "tau": TAU,
        "n_baseline_dets_as_gt": len(anns), "n_pipeline_dets": len(dets),
        "agreement_map50": round(agreement_map50, 4),
        "agreement_map5095": round(agreement_map5095, 4),
        "interpretation": "pipeline detections scored against baseline detections as GT; "
                          "1.0 = perfect reproduction of the uncompressed model.",
    }
    for k, v in res.items():
        log.log(f"{k}: {v}")
    log.save_json(res)
    log.finalize()


if __name__ == "__main__":
    main()
