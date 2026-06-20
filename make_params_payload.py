#!/usr/bin/env python3
"""Figure: parameter count vs analytic INT8 split payload across detection architectures."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent
TEAL, ORANGE, RED, GREY = "#1f7a8c", "#e07a2f", "#c0392b", "#6b6b6b"

# (name, params M, INT8 payload KB, colour, viable, label dx, dy in pts, ha)
PTS = [
    ("YOLOv8n",       3.20,   700,  TEAL,   True,   8,  -16, "left"),
    ("YOLO11n",       2.62,  1100,  ORANGE, False,  -8,  10, "right"),
    ("YOLO26n",       2.57,  1100,  ORANGE, False,  -8, -20, "right"),
    ("NanoDet-Plus",  1.20,  1270,  ORANGE, False,   8,  10, "left"),
    ("PP-YOLOE-s",    7.90,  1400,  ORANGE, False,   8,   8, "left"),
    ("MobileNetV3",   3.40,   400,  GREY,   False,  10,  -4, "left"),
    ("RetinaNet",    36.30, 17860,  RED,    False, -10,   8, "right"),
    ("Faster R-CNN", 41.10, 17860,  RED,    False,   8, -18, "left"),
]
BUDGET_KB = 1024  # representative 1 MB edge byte budget


def main():
    fig, ax = plt.subplots(figsize=(7.4, 4.8), dpi=200)
    ax.axhspan(10, BUDGET_KB, color="#e8f5e9", zorder=0)
    ax.axhline(BUDGET_KB, color="#2e7d32", ls="--", lw=1.3, zorder=1)
    ax.text(43, BUDGET_KB * 1.12, "1 MB edge budget", color="#2e7d32", fontsize=8.5,
            ha="right", va="bottom", fontweight="bold")

    for name, p, kb, c, viable, dx, dy, ha in PTS:
        ax.scatter([p], [kb], s=200 if viable else 110, color=c,
                   marker="*" if viable else "o", edgecolor="black", lw=0.7, zorder=5)
        ax.annotate(name, (p, kb), textcoords="offset points", xytext=(dx, dy),
                    fontsize=8.5, color=c, ha=ha,
                    fontweight="bold" if viable else "normal")

    # highlight the decoupling: YOLOv8n -> YOLO11n (fewer params, bigger payload)
    ax.annotate("", xy=(2.66, 1040), xytext=(3.16, 760),
                arrowprops=dict(arrowstyle="->", color="#444", lw=1.4,
                                connectionstyle="arc3,rad=0.25"), zorder=4)
    ax.text(4.05, 880, "fewer params,\nlarger payload", fontsize=7.8, color="#444",
            style="italic", ha="left")

    ax.set_yscale("log")
    ax.set_xlabel("Parameters (millions)")
    ax.set_ylabel("Split payload, INT8 (KB, log scale)")
    ax.set_title("Split feasibility is set by channel width, not parameter count")
    ax.grid(True, which="both", ls=":", alpha=0.45)
    ax.set_xlim(0, 46)
    ax.set_ylim(200, 40000)
    fig.text(0.5, -0.02,
             "Payloads computed analytically from backbone tensor shapes; YOLOv5n and RT-DETR "
             "omitted (architectural mismatch / disqualified on latency).",
             ha="center", fontsize=7, color=GREY)

    out = REPO / "paper" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_params_payload.{ext}", bbox_inches="tight", facecolor="white")
    print("[saved] paper/figures/fig_params_payload.pdf (+png)")


if __name__ == "__main__":
    main()
