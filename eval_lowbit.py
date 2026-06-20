"""Lossy, fidelity-preserving compression sweep: how small can the payload go without losing
accuracy? Varies quantization bit-width (8/6/4, per-tensor and per-channel) and sparsity tau,
reporting behavioral fidelity and the lzma-coded payload for each, plus an mAP mode for a
chosen config."""

from __future__ import annotations
import argparse
import lzma
import random
from pathlib import Path
import numpy as np
import torch
from output_logger import ResultLogger
from matching_robustness_experiments import (extract_sfp, threshold_abs, inject_and_detect,
                                             fidelity, LAYERS, TAU, CONF, VAL_DIR)

# canonical dense bytes at 8-bit (the paper's 700 KB worst case) for scaling reported sizes
CANON8 = sum(c * h * w for c, h, w in [(64, 80, 80), (128, 40, 40), (256, 20, 20)]) / 1024


def quant_nbit(t, bits, per_channel):
    levels = (1 << bits) - 1
    if per_channel:
        mn = t.amin(dim=(0, 2, 3), keepdim=True); mx = t.amax(dim=(0, 2, 3), keepdim=True)
    else:
        mn, mx = t.min(), t.max()
    zero = (t == 0)
    scale = torch.clamp((mx - mn) / levels, min=1e-8)
    q = torch.round((t - mn) / scale).clamp(0, levels)
    deq = q * scale + mn
    deq[zero] = 0.0
    return deq, q.to(torch.uint8)


CONFIGS = [   # (label, bits, per_channel, tau)
    ("8b/per-tensor/t0.05", 8, False, 0.05),
    ("6b/per-tensor/t0.05", 6, False, 0.05),
    ("6b/per-channel/t0.05", 6, True, 0.05),
    ("4b/per-tensor/t0.05", 4, False, 0.05),
    ("4b/per-channel/t0.05", 4, True, 0.05),
    ("8b/per-tensor/t0.10", 8, False, 0.10),
    ("mixed-pc 8/6/4 (L9/L6/L4)", {9: 8, 6: 6, 4: 4}, True, 0.05),
]


def map_for(model, bits, per_channel, tau, data, conf):
    def mk(b):
        def hook(m, i, o):
            return quant_nbit(threshold_abs(o, tau), b, per_channel)[0]
        return hook
    hs = [model.model.model[l].register_forward_hook(mk(bits[l] if isinstance(bits, dict) else bits)) for l in LAYERS]
    try:
        r = model.val(data=data, split="val", verbose=False, conf=conf, workers=0)
        return float(r.box.map50), float(r.box.map)
    finally:
        for h in hs:
            h.remove()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--map", action="store_true", help="run mAP (conf 0.001) for each config instead of fidelity")
    ap.add_argument("--weights", default="yolov8n.pt", help="detector weights (e.g. VisDrone best.pt)")
    ap.add_argument("--val-dir", default=None, help="image dir for fidelity (default: COCO_VAL_DIR)")
    ap.add_argument("--data", default="coco.yaml", help="Ultralytics data yaml for --map (e.g. VisDrone.yaml)")
    args = ap.parse_args()
    random.seed(42); torch.manual_seed(42)
    from ultralytics import YOLO
    model = YOLO(args.weights)
    log = ResultLogger("eval_lowbit")

    if args.map:
        log.log("COCO val2017 mAP @ conf=0.001 per config")
        rows = []
        base50, base95 = map_for(model, 8, False, 0.0, args.data, 0.001)  # tau=0 8b ~ baseline
        log.log(f"[baseline 8b/t0] mAP@50={base50:.4f}")
        for label, b, pc, tau in CONFIGS:
            m50, m95 = map_for(model, b, pc, tau, args.data, 0.001)
            rows.append({"config": label, "map50": round(m50, 4), "map5095": round(m95, 4),
                         "map50_delta": round(base50 - m50, 4)})
            log.log(f"[{label}] mAP@50={m50:.4f} (delta {base50-m50:+.4f})")
        log.save_json({"baseline_map50": round(base50, 4), "configs": rows})
        log.finalize(); return

    vdir = Path(args.val_dir) if args.val_dir else VAL_DIR
    imgs = random.Random(42).sample(sorted(str(p) for p in vdir.glob("*.jpg")), min(args.limit, len(list(vdir.glob("*.jpg")))))
    log.log(f"fidelity + lzma payload per config | n={len(imgs)} (canon 8b dense={CANON8:.0f} KB)")
    fids = {c[0]: [] for c in CONFIGS}
    kbs = {c[0]: [] for c in CONFIGS}
    for k, img in enumerate(imgs):
        raw, base = extract_sfp(model, img)
        for label, b, pc, tau in CONFIGS:
            deq, codes = {}, []
            for l in LAYERS:
                bl = b[l] if isinstance(b, dict) else b
                d, q = quant_nbit(threshold_abs(raw[l], tau), bl, pc)
                deq[l] = d; codes.append(q.cpu().numpy().tobytes())
            pipe = inject_and_detect(model, deq, img)
            fids[label].append(fidelity(base, pipe, "greedy"))
            kbs[label].append(len(lzma.compress(b"".join(codes))) / 1024)
        if (k + 1) % 50 == 0:
            log.log(f"  {k+1}/{len(imgs)}")

    rows = []
    for label, b, pc, tau in CONFIGS:
        f = float(np.mean(fids[label])) * 100
        kb = float(np.mean(kbs[label]))
        # analytic dense at b bits (canonical worst case), and lzma'd payload scaled to canonical
        dense_b = (sum({4: 400.0, 6: 200.0, 9: 100.0}[l] * b[l] / 8 for l in LAYERS)
                   if isinstance(b, dict) else CANON8 * b / 8)
        rows.append({"config": label, "bits": b, "per_channel": pc, "tau": tau,
                     "fidelity_pct": round(f, 2), "lzma_kb": round(kb, 1),
                     "dense_canon_kb": round(dense_b, 0)})
    for r in rows:
        log.log(f"{r['config']:<22} fid={r['fidelity_pct']:>6.2f}%  lzma={r['lzma_kb']:>6.1f} KB  "
                f"(dense {r['dense_canon_kb']:.0f} KB)")
    log.save_json({"n_images": len(imgs), "configs": rows})
    log.finalize()


if __name__ == "__main__":
    main()
