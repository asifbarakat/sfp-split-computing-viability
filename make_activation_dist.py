#!/usr/bin/env python3
"""Figure: SFP-layer activation-magnitude distributions across backbone families, with the
deployed threshold tau=0.05 marked. Explains *why* a fixed magnitude threshold transfers
(aligned activation scale) or would need the percentile-adaptive variant (shifted scale).

YOLOv8n (layers 4/6/9) and YOLO11n (4/6/10) are the real COCO detectors (rigorous core).
NanoDet-Plus's backbone is shown via torchvision ShuffleNetV2-1.0x (stride 8/16/32) as an
ImageNet-pretrained *proxy* -- the COCO-trained end-to-end run is future work.

Output: paper/figures/fig_activation_dist.pdf (+png)
Env: set COCO_VAL_DIR to a val2017 image folder (falls back to datasets/coco/images/val2017).
"""
from __future__ import annotations
import os, random
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent
TAU = 0.05
N_IMG = 60
PER_IMG_SAMPLE = 40000          # subsample |act| values per image per model (memory)
SEED = 42
TEAL, ORANGE, GREY = "#1f7a8c", "#e07a2f", "#6b6b6b"

val_dir = Path(os.environ.get("COCO_VAL_DIR", REPO / "datasets/coco/images/val2017"))


def sample_imgs():
    imgs = sorted(str(p) for p in val_dir.glob("*.jpg"))
    if not imgs:
        raise SystemExit(f"no images in {val_dir}; set COCO_VAL_DIR")
    return random.Random(SEED).sample(imgs, min(N_IMG, len(imgs)))


def yolo_mags(weights, layers, imgs):
    """Pooled |activation| magnitudes over the SFP layers of an Ultralytics model."""
    from ultralytics import YOLO
    model = YOLO(weights)
    feats, vals = {}, []
    hs = [model.model.model[l].register_forward_hook(
            (lambda L: (lambda m, i, o: feats.__setitem__(L, o.detach())))(l)) for l in layers]
    rng = np.random.default_rng(SEED)
    for img in imgs:
        feats.clear()
        model.predict(img, verbose=False, device="cpu")
        for l in layers:
            a = feats[l].abs().flatten().cpu().numpy()
            if a.size > PER_IMG_SAMPLE:
                a = a[rng.integers(0, a.size, PER_IMG_SAMPLE)]
            vals.append(a)
    for h in hs:
        h.remove()
    return np.concatenate(vals)


def shufflenet_mags(imgs):
    """|activation| magnitudes at ShuffleNetV2 stride 8/16/32 (NanoDet backbone proxy)."""
    import cv2
    from torchvision.models import shufflenet_v2_x1_0
    m = shufflenet_v2_x1_0(weights="DEFAULT").eval()
    vals, rng = [], np.random.default_rng(SEED)
    with torch.no_grad():
        for img in imgs:
            im = cv2.cvtColor(cv2.imread(img), cv2.COLOR_BGR2RGB)
            im = cv2.resize(im, (640, 640)).astype(np.float32) / 255.0
            x = torch.from_numpy(im).permute(2, 0, 1).unsqueeze(0)
            y = m.maxpool(m.conv1(x))
            for stage in (m.stage2, m.stage3, m.stage4):
                y = stage(y)
                a = y.abs().flatten().numpy()
                if a.size > PER_IMG_SAMPLE:
                    a = a[rng.integers(0, a.size, PER_IMG_SAMPLE)]
                vals.append(a)
    return np.concatenate(vals)


def main():
    random.seed(SEED); torch.manual_seed(SEED)
    imgs = sample_imgs()
    series = [
        ("YOLOv8n (L4/6/9)", yolo_mags("yolov8n.pt", [4, 6, 9], imgs), TEAL, "-"),
        ("YOLO11n (L4/6/10)", yolo_mags("yolo11n.pt", [4, 6, 10], imgs), ORANGE, "-"),
        ("NanoDet backbone: ShuffleNetV2 (proxy)", shufflenet_mags(imgs), GREY, "--"),
    ]

    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
    bins = np.logspace(-4, 1.5, 70)
    for name, v, c, ls in series:
        v = v[v > 0]
        ax.hist(v, bins=bins, density=True, histtype="step", color=c, ls=ls, lw=2.0, label=name)
    ax.axvline(TAU, color="#c0392b", lw=1.6, ls=":")
    ax.text(TAU * 1.18, ax.get_ylim()[1] * 0.55, r"deployed $\tau=0.05$", color="#c0392b",
            fontsize=9, fontweight="bold", va="center", ha="left", rotation=90,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.set_xscale("log")
    ax.set_xlabel(r"SFP-layer activation magnitude $|F|$ (log scale)")
    ax.set_ylabel("Density")
    ax.set_title("Activation-magnitude scale aligns across the YOLO family; $\\tau=0.05$ transfers")
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.95)
    ax.grid(True, which="both", ls=":", alpha=0.4)

    out = REPO / "paper" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_activation_dist.{ext}", bbox_inches="tight", facecolor="white")
    print(f"[saved] paper/figures/fig_activation_dist.pdf (+png)  n={len(imgs)} imgs")
    for name, v, *_ in series:
        print(f"  {name:42s} median|F|={np.median(v):.4f}  P{int((v<TAU).mean()*100)}<tau")


if __name__ == "__main__":
    main()
