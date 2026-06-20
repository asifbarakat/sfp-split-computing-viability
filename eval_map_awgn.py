#!/usr/bin/env python3
"""
eval_map_awgn.py -- Consistent mAP on full COCO val2017 at the STANDARD COCO protocol.

Supersedes map.py (coco8, 8 images) and map2.py (coco128, 128 images), which produced the
mislabeled "COCO val2017" AWGN table. Everything here runs on the FULL val2017 split at
conf=0.001 (Ultralytics/COCO standard) so every mAP number in the paper shares one protocol.

Produces, via Ultralytics model.val():
  * baseline mAP@50 / mAP@50:95          (no hooks)
  * SFP-pipeline mAP                      (sparsity tau=0.05 + INT8 injected at layers 4/6/9)
  * AWGN SNR sweep mAP@50                 (Gaussian noise injected at 4/6/9, SNR in dB)

Desktop GPU task. Output JSON -> pi5_results/ via ResultLogger.

    python eval_map_awgn.py
    python eval_map_awgn.py --smoke    # coco128, quick sanity check of the plumbing
"""

from __future__ import annotations

import argparse
import torch
from output_logger import ResultLogger

LAYERS = [4, 6, 9]
TAU = 0.05
SNR_LEVELS = [100.0, 20.0, 15.0, 10.0, 5.0]


def add_awgn(t, snr_db):
    if snr_db >= 100:
        return t
    sig = torch.mean(t ** 2)
    noise_power = sig / (10 ** (snr_db / 10.0))
    return t + torch.sqrt(noise_power) * torch.randn_like(t)


def awgn_hook(snr_db):
    def h(m, i, o):
        if isinstance(o, tuple):
            return tuple(add_awgn(t, snr_db) for t in o)
        return add_awgn(o, snr_db)
    return h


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


def val_map(model, data, conf, hooks=None):
    handles = []
    if hooks:
        for l in LAYERS:
            handles.append(model.model.model[l].register_forward_hook(hooks))
    try:
        m = model.val(data=data, split="val", verbose=False, conf=conf, workers=0)
        return float(m.box.map50), float(m.box.map)
    finally:
        for h in handles:
            h.remove()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--conf", type=float, default=0.001)   # standard COCO protocol
    args = ap.parse_args()
    data = "coco128.yaml" if args.smoke else "coco.yaml"

    torch.manual_seed(42)
    from ultralytics import YOLO
    logger = ResultLogger("eval_map_awgn")
    logger.log(f"data={data}  conf={args.conf}  (standard COCO protocol)")
    model = YOLO(args.weights)

    base50, base5095 = val_map(model, data, args.conf)
    logger.log(f"[baseline]  mAP@50={base50:.4f}  mAP@50:95={base5095:.4f}")

    pipe50, pipe5095 = val_map(model, data, args.conf, hooks=pipeline_hook)
    logger.log(f"[pipeline]  mAP@50={pipe50:.4f}  mAP@50:95={pipe5095:.4f}  "
               f"(delta@50={abs(base50-pipe50):.4f})")

    sweep = []
    for snr in SNR_LEVELS:
        m50, _ = val_map(model, data, args.conf, hooks=awgn_hook(snr))
        sweep.append({"snr_db": snr, "map50": round(m50, 4)})
        logger.log(f"[AWGN SNR={snr:>5}] mAP@50={m50:.4f}")

    logger.set_result("dataset", "COCO val2017" if not args.smoke else "COCO128")
    logger.set_result("conf_threshold", args.conf)
    logger.set_result("iou_protocol", "Ultralytics standard")
    logger.set_result("baseline", {"map50": round(base50, 4), "map5095": round(base5095, 4)})
    logger.set_result("pipeline", {"map50": round(pipe50, 4), "map5095": round(pipe5095, 4),
                                   "map50_delta": round(abs(base50 - pipe50), 4),
                                   "map5095_delta": round(abs(base5095 - pipe5095), 4)})
    logger.set_result("awgn_sweep", sweep)
    logger.finalize()


if __name__ == "__main__":
    main()
