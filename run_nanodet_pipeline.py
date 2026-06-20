#!/usr/bin/env python3
"""End-to-end SFP pipeline on NanoDet-Plus (ShuffleNetV2 backbone), static and percentile-adaptive
thresholds, measuring achieved sparsity and behavioral fidelity vs the uncompressed detector.

This is the cross-FAMILY validation deferred in the paper: the YOLO-family transfer is in
eval_yolo11n_pipeline.py; NanoDet-Plus is a different family (ShuffleNetV2 + Ghost-PAN) whose
backbone activation scale is shifted (see fig_activation_dist), so it is the test case for the
percentile-adaptive variant.

PREPARED, NOT RUN in the paper's Windows/torch-2.7 environment (nanodet has no PyPI wheel and its
pinned deps conflict here). Run on a clean Linux/GPU env:

    git clone https://github.com/RangiLyu/nanodet && cd nanodet && pip install -e .
    # download nanodet-plus-m_320 (or _416) config + checkpoint from the repo's model zoo
    python run_nanodet_pipeline.py --config CONFIG.yml --weights CKPT.pth \
           --val-dir /path/to/coco/val2017 --imgsz 320 --limit 200

Outputs a JSON (static + adaptive fidelity, achieved sparsity) via output_logger.ResultLogger,
matching the schema of eval_yolo11n_pipeline.py so results wire straight into the paper.
"""
from __future__ import annotations
import argparse, os, random
from pathlib import Path
import numpy as np
import torch

# NanoDet imports (only available where nanodet is installed)
try:
    from nanodet.util import load_config, load_model_weight, cfg
    from nanodet.model.arch import build_model
    from nanodet.data.batch_process import stack_batch_img
    from nanodet.data.transform import Pipeline
    _HAVE_NANODET = True
except Exception as e:  # pragma: no cover -- prepared-not-run guard
    _HAVE_NANODET = False
    _IMPORT_ERR = e

TAU = 0.05
SEED = 42


# ---- compression operators (identical scale convention to the YOLO pipeline) --------------- #
def thr_abs(t, tau):
    """Static magnitude threshold in the activation's native scale."""
    return torch.where(t.abs() < tau, torch.zeros_like(t), t)


def thr_pct(t, k):
    """Percentile-adaptive threshold: zero the smallest-|.| fraction to hit ~k% sparsity."""
    flat = t.abs().flatten()
    cut = torch.quantile(flat, k)
    return torch.where(t.abs() < cut, torch.zeros_like(t), t)


def quant_uint8(t):
    """Per-tensor min-max uint8 round-trip with zero-mask preservation."""
    mask = t != 0
    lo, hi = t.min(), t.max()
    scale = (hi - lo) / 255.0 if hi > lo else torch.tensor(1.0)
    q = torch.clamp(((t - lo) / scale).round(), 0, 255)
    deq = q * scale + lo
    return deq * mask  # pruned-to-zero stays zero


def sparsity(t):
    return float((t == 0).float().mean())


# ---- NanoDet hooks: capture / inject the 3 backbone feature maps --------------------------- #
def run_with_backbone(model, hook_fn, x):
    """Forward the detector, intercepting model.backbone's output via hook_fn(feats)->feats."""
    h = model.backbone.register_forward_hook(lambda m, i, o: hook_fn(o))
    try:
        with torch.no_grad():
            return model(x)
    finally:
        h.remove()


def compress_feats(feats, mode, tau=TAU, k=0.07):
    """feats: tuple/list of 3 backbone tensors (stride 8/16/32). Returns compressed tuple + sparsity."""
    out, sps = [], []
    for f in feats:
        thr = thr_abs(f, tau) if mode == "static" else thr_pct(f, k)
        sps.append(sparsity(thr))
        out.append(quant_uint8(thr))
    return tuple(out), float(np.mean(sps))


# ---- behavioral fidelity (count 0.4 + F1 0.4 + conf 0.2, greedy IoU>=0.5) ------------------- #
def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, x2 - x1), max(0, y2 - y1)
    inter = iw * ih
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def fidelity(base, pipe):
    """base/pipe: lists of (x1,y1,x2,y2,score,label). Mirrors eval_yolo11n_pipeline.fidelity."""
    if not base:
        return 1.0 if not pipe else 0.0
    r_count = min(len(pipe), len(base)) / max(len(pipe), len(base)) if (pipe or base) else 1.0
    matched, used = 0, set()
    confs = []
    for d in sorted(base, key=lambda z: -z[4]):
        best, bj = 0.5, -1
        for j, p in enumerate(pipe):
            if j in used or p[5] != d[5]:
                continue
            v = iou(d[:4], p[:4])
            if v >= best:
                best, bj = v, j
        if bj >= 0:
            used.add(bj); matched += 1; confs.append(1 - abs(d[4] - pipe[bj][4]))
    prec = matched / len(pipe) if pipe else 0.0
    rec = matched / len(base)
    f1 = 2*prec*rec/(prec+rec) if (prec+rec) else 0.0
    p_conf = float(np.mean(confs)) if confs else 0.0
    return 0.4*r_count + 0.4*f1 + 0.2*p_conf


def detections_from(meta, model, results):
    """Adapt NanoDet head output to [(x1,y1,x2,y2,score,label), ...] above conf 0.25.
    NOTE: exact postprocess keys vary by nanodet version; adjust if the schema differs."""
    dets = []
    res = results[0] if isinstance(results, (list, tuple)) else results
    for label, boxes in res.items():
        for b in boxes:
            if b[4] >= 0.25:
                dets.append((b[0], b[1], b[2], b[3], float(b[4]), int(label)))
    return dets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--val-dir", required=True)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--pct", type=float, default=0.07, help="target sparsity for adaptive mode")
    args = ap.parse_args()

    if not _HAVE_NANODET:
        raise SystemExit(f"nanodet not importable here ({_IMPORT_ERR}); run on an env with nanodet "
                         f"installed (see module docstring).")

    from output_logger import ResultLogger
    random.seed(SEED); torch.manual_seed(SEED)
    load_config(cfg, args.config)
    model = build_model(cfg.model)
    ckpt = torch.load(args.weights, map_location="cpu")
    load_model_weight(model, ckpt, logger=None)
    model.eval()
    pipe_tf = Pipeline(cfg.data.val.pipeline, cfg.data.val.keep_ratio)

    imgs = sorted(str(p) for p in Path(args.val_dir).glob("*.jpg"))
    imgs = random.Random(SEED).sample(imgs, min(args.limit, len(imgs)))
    log = ResultLogger("run_nanodet_pipeline")
    log.log(f"n={len(imgs)} imgsz={args.imgsz} tau={TAU} pct={args.pct}")

    import cv2
    fids = {"static": [], "adaptive": []}
    spss = {"static": [], "adaptive": []}
    for img in imgs:
        raw = cv2.imread(img)
        meta = dict(id=0, img=raw)
        meta = pipe_tf(None, meta, cfg.data.val.input_size)
        x = stack_batch_img([torch.from_numpy(meta["img"]).float()], divisible=32)

        captured = {}
        base = detections_from(meta, model, run_with_backbone(
            model, lambda o: (captured.__setitem__("f", o) or o), x))
        base = detections_from(meta, model, model.head.post_process(base, meta)) if False else base

        for mode in ("static", "adaptive"):
            comp, sp = compress_feats(captured["f"], mode, k=args.pct)
            res = run_with_backbone(model, lambda o: comp, x)
            pipe = detections_from(meta, model, res)
            fids[mode].append(fidelity(base, pipe))
            spss[mode].append(sp)

    out = {"n": len(imgs), "imgsz": args.imgsz,
           "static":   {"fidelity_pct": 100*float(np.mean(fids["static"])),  "sparsity_pct": 100*float(np.mean(spss["static"]))},
           "adaptive": {"fidelity_pct": 100*float(np.mean(fids["adaptive"])), "sparsity_pct": 100*float(np.mean(spss["adaptive"]))}}
    log.log(f"static   fidelity={out['static']['fidelity_pct']:.2f}%  sparsity={out['static']['sparsity_pct']:.1f}%")
    log.log(f"adaptive fidelity={out['adaptive']['fidelity_pct']:.2f}%  sparsity={out['adaptive']['sparsity_pct']:.1f}%")
    log.set_result("nanodet_pipeline", out)
    log.finalize()


if __name__ == "__main__":
    main()
