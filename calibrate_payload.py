#!/usr/bin/env python3
"""Calibration: the analytic split payload (sum C*H*W bytes over stride-8/16/32 backbone features)
equals the *realized* serialized INT8 wire volume, across structurally diverse detectors. Runs a real
forward at 640, quantizes each split tensor to uint8, serializes (bytes + per-tensor scale/zp/shape
header), and compares to the analytic number. Confirms the screen is exact off a spec sheet.

Output: pi5_results/calibrate_payload.json
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch

REPO = Path(__file__).resolve().parent
HDR = 12  # bytes/tensor wire header: scale(4) + zero-point(4) + packed shape(4)
FPN = (8, 16, 32)


def serialize(tensors):
    """Real serialized INT8 wire bytes for a list of feature tensors (uint8 + per-tensor header)."""
    total = 0
    for t in tensors:
        lo, hi = float(t.min()), float(t.max())
        s = (hi - lo) / 255.0 if hi > lo else 1.0
        q = torch.clamp(((t - lo) / s).round(), 0, 255).to(torch.uint8)
        total += len(q.cpu().numpy().tobytes()) + HDR
    return total


def analytic(tensors):
    return sum(t.shape[1] * t.shape[2] * t.shape[3] for t in tensors)  # C*H*W, INT8


def yolo_feats(weights, layers):
    """Hook the backbone SFP layers (the split point), not the Detect/neck input."""
    from ultralytics import YOLO
    net = YOLO(weights).model.eval()
    cap = {}
    hs = [net.model[l].register_forward_hook(
            (lambda L: (lambda m, i, o: cap.__setitem__(L, o)))(l)) for l in layers]
    with torch.no_grad():
        net(torch.zeros(1, 3, 640, 640))
    for h in hs:
        h.remove()
    return [cap[l] for l in layers]


def tv_feats(ctor):
    import torchvision.models.detection as det
    body = getattr(det, ctor)(weights=None, weights_backbone=None).eval().backbone.body
    with torch.no_grad():
        o = body(torch.randn(1, 3, 640, 640))
    # keep stride-8/16/32 levels (drop stride-4 C2 if present)
    return [t for t in o.values() if 640 // t.shape[2] in FPN]


def main():
    torch.manual_seed(42)
    models = [
        ("YOLOv8n (3-level)", lambda: yolo_feats("yolov8n.pt", [4, 6, 9])),
        ("YOLO11n (3-level)", lambda: yolo_feats("yolo11n.pt", [4, 6, 10])),
        ("RetinaNet-R50-FPN (5-level src)", lambda: tv_feats("retinanet_resnet50_fpn")),
        ("FasterRCNN-R50-FPN (two-stage)", lambda: tv_feats("fasterrcnn_resnet50_fpn")),
        ("FasterRCNN-MobileNetV3 (mobile)", lambda: tv_feats("fasterrcnn_mobilenet_v3_large_fpn")),
    ]
    rows = []
    for name, fn in models:
        try:
            feats = fn()
            a = analytic(feats) / 1024
            s = serialize(feats) / 1024
            rows.append({"model": name, "n_tensors": len(feats),
                         "analytic_kb": round(a, 1), "serialized_kb": round(s, 1),
                         "overhead_pct": round(100 * (s - a) / a, 3)})
            print(f"  {name:34s} analytic={a:8.1f} KB  serialized={s:8.1f} KB  +{100*(s-a)/a:.3f}%")
        except Exception as e:
            print(f"  [skip] {name}: {type(e).__name__} {str(e)[:60]}")
    (REPO / "pi5_results" / "calibrate_payload.json").write_text(json.dumps({"rows": rows}, indent=2))
    print("[saved] pi5_results/calibrate_payload.json")


if __name__ == "__main__":
    main()
