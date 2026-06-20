#!/usr/bin/env python3
"""
make_graphical_abstract.py -- Render an Elsevier-compliant graphical abstract.

Elsevier graphical-abstract spec: a single landscape image, minimum 531 x 1328 px
(h x w). We render at 2x for crispness, content edge-to-edge so it reads large at text width.

Narrative (left-to-right, top-to-bottom):
  (1) FEASIBILITY  -- which detectors can be split at all (channel width, not params);
  (2) METHOD       -- the zero-parameter SFP pipeline, edge -> cloud;
  (3) WHEN IT WINS -- compute-placement economics (fan-out / privacy);
  (4) RESULTS      -- the headline numbers.

Pure matplotlib. Output: paper/graphical_abstract_v2.png
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from pathlib import Path

# ---- palette ---------------------------------------------------------------- #
TEAL = "#1f7a8c"
TEAL_D = "#0f4c5c"
ORANGE = "#e07a2f"
LIGHT = "#e8f3f5"
GREEN = "#2a9d6f"
RED = "#c0504d"
BLUE = "#3a6ea5"
GREY = "#404040"
PANEL = "#f4f8f9"

W, H = 1328, 560
fig = plt.figure(figsize=(W / 100, H / 100), dpi=200)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
ax.invert_yaxis()


def box(x, y, w, h, fc, ec=None, text="", tc="white", fs=12, rad=10, lw=1.7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=2,rounding_size={rad}",
                                fc=fc, ec=ec or fc, lw=lw, zorder=2))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc,
                fontsize=fs, fontweight="bold", zorder=3, linespacing=1.25)


def arrow(x1, y1, x2, y2, color=TEAL, lw=4.0, ms=22):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=ms,
                                 lw=lw, color=color, zorder=4, shrinkA=0, shrinkB=0))


# ============================ TITLE ========================================== #
ax.text(W / 2, 22, "When Zero-Parameter Split Computing Wins",
        ha="center", va="center", color=TEAL_D, fontsize=18, fontweight="bold")
ax.text(W / 2, 45, "Training-Free Feature Transmission for CPU-Only IoT Surveillance",
        ha="center", va="center", color=TEAL, fontsize=11.5, fontweight="bold")

# ============================ BAND A: PIPELINE (METHOD) ====================== #
yP = 132          # vertical centre of the pipeline row
bh = 76
yt = yP - bh / 2

def plabel(cx, txt):
    ax.text(cx, yt - 13, txt, ha="center", color=GREY, fontsize=10, fontweight="bold")

# EDGE
ex, ew = 40, 196
plabel(ex + ew / 2, "EDGE DEVICE (Raspberry Pi 5)")
box(ex, yt, ew, bh, LIGHT, TEAL, "IoT camera +\nYOLOv8n backbone\n(Layers 0-9)", tc=TEAL_D, fs=10.5)

# arrow -> SFP
arrow(ex + ew + 6, yP, ex + ew + 52, yP)

# SFP mini-pyramid
sx = ex + ew + 60
plabel(sx + 56, "SFP (L4/6/9)")
ax.add_patch(Rectangle((sx, yP - 38), 30, 76, fc=BLUE, ec="none", zorder=3))
ax.add_patch(Rectangle((sx + 38, yP - 28), 26, 56, fc=GREEN, ec="none", zorder=3))
ax.add_patch(Rectangle((sx + 72, yP - 19), 22, 38, fc=RED, ec="none", zorder=3))
sfw = 94

# arrow -> compress
arrow(sx + sfw + 6, yP, sx + sfw + 52, yP)

# COMPRESS
cx, cw = sx + sfw + 60, 234
ax.text(cx + cw / 2, yt - 13, "Train-free compression", ha="center", color=GREY,
        fontsize=10, fontweight="bold")
box(cx, yt, cw, bh, ORANGE, text="", rad=12)
ax.text(cx + cw / 2, yP - 22, "Sparsity + per-channel INT8", ha="center", va="center",
        color="white", fontsize=8.8, fontweight="bold")
ax.text(cx + cw / 2, yP + 2, "700 KB $\\rightarrow$ 270 KB", ha="center", va="center",
        color="white", fontsize=13.5, fontweight="bold")
ax.text(cx + cw / 2, yP + 24, "zero params, 99.9% kept", ha="center", va="center",
        color="white", fontsize=9, fontweight="bold")

# network arrow (1 Mbps)
nx1 = cx + cw + 10
arrow(nx1, yP, nx1 + 80, yP, color=TEAL)
ax.text(nx1 + 40, yP - 16, "1 Mbps link", ha="center", color=TEAL_D, fontsize=8, fontweight="bold")

# CLOUD
clx, clw = nx1 + 92, 196
plabel(clx + clw / 2, "CLOUD SERVER")
box(clx, yt, clw, bh, LIGHT, TEAL, "Dequantize +\nNeck & Head\n(Layers 10-22)", tc=TEAL_D, fs=10.5)

# arrow -> detections
arrow(clx + clw + 6, yP, clx + clw + 52, yP)

# DETECTIONS
dx, dw = clx + clw + 60, 150
plabel(dx + dw / 2, "Detections")
box(dx, yt, dw, bh, "#dfe7ea", TEAL, "", rad=8)
ax.add_patch(Rectangle((dx + 16, yP - 14), dw - 32, 34, fc="#b9c7cc", ec="none", zorder=2))
for i, bw in enumerate([16, 22, 14, 18]):
    ax.add_patch(Rectangle((dx + 26 + i * 30, yP - 9), bw, 26, fc="none", ec=ORANGE, lw=1.7, zorder=3))

# ============================ BAND B: FEASIBILITY + WHEN-IT-WINS ============= #
by, bH = 196, 224                      # band top and height
# ---- left panel: FEASIBILITY -------------------------------------------------#
lx, lw_ = 40, 612
box(lx, by, lw_, bH, PANEL, "#cfe0e4", "", rad=10, lw=1.4)
ax.text(lx + 20, by + 26, "1. WHEN IT'S FEASIBLE", ha="left", color=TEAL_D,
        fontsize=12.5, fontweight="bold")
ax.text(lx + 20, by + 48, "Split payload $\\propto$ stride-8 channel width",
        ha="left", color=GREY, fontsize=9.5)

# mini bar chart: budget line + two bars
base_y = by + bH - 34            # bar baseline
budget_y = by + 124              # 1 MB budget line (lower y = higher payload)
ax.plot([lx + 40, lx + lw_ - 30], [budget_y, budget_y], color="#2e7d32", ls="--", lw=1.5, zorder=3)
ax.text(322, budget_y - 9, "$\\approx$1 MB payload budget", ha="center", color="#2e7d32",
        fontsize=8.3, fontweight="bold", zorder=6)

def bar(xc, top_y, color, val, sub, ok):
    ax.add_patch(Rectangle((xc - 52, top_y), 104, base_y - top_y, fc=color, ec="black",
                           lw=0.6, zorder=4))
    mark = "$\\checkmark$" if ok else "$\\times$"
    mc = GREEN if ok else RED
    ax.text(xc, top_y - 12, f"{val}  {mark}", ha="center", color=mc, fontsize=10, fontweight="bold")
    ax.text(xc, base_y + 17, sub, ha="center", va="top", color=GREY, fontsize=8.4)

# YOLOv8n: 64ch -> 700 KB (under budget) ; wide: 116-128ch -> >1 MB (over)
bar(lx + 170, budget_y + 30, GREEN, "700 KB", "YOLOv8n (64-ch stride-8)", True)
bar(lx + 420, budget_y - 50, RED, ">1 MB", "YOLO11n / PP-YOLOE / NanoDet (116-128 ch)", False)

# ---- right panel: WHEN IT WINS ----------------------------------------------#
rx, rw = 676, 612
box(rx, by, rw, bH, PANEL, "#cfe0e4", "", rad=10, lw=1.4)
ax.text(rx + 20, by + 26, "2. WHEN IT WINS", ha="left", color=TEAL_D,
        fontsize=12.5, fontweight="bold")
ax.text(rx + 20, by + 48, "Feature transmission wins on compute placement, not bytes",
        ha="left", color=GREY, fontsize=9.5)

# fan-out: 1 server -> many cameras (1.82x), kept compact so it clears the text below
srv_x, srv_y = rx + 70, by + 116
box(srv_x - 46, srv_y - 24, 92, 48, TEAL, text="CPU\nserver", fs=9.5, rad=8)
cam_x = rx + 244
for dy in (-36, 0, 36):
    arrow(srv_x + 48, srv_y, cam_x - 18, srv_y + dy, color=GREY, lw=1.6, ms=11)
    ax.add_patch(Rectangle((cam_x - 14, srv_y + dy - 11), 26, 22, fc="white", ec=TEAL, lw=1.4, zorder=4))
    ax.add_patch(Rectangle((cam_x - 6, srv_y + dy - 5), 10, 10, fc=TEAL, ec="none", zorder=5))
ax.text(cam_x + 30, srv_y, "$\\mathbf{1.82\\times}$ more\ncameras / server", ha="left",
        va="center", color=TEAL_D, fontsize=11, fontweight="bold", linespacing=1.15)

ax.text(rx + 20, by + bH - 30,
        "Wins when the cloud is the bottleneck (fan-out) or pixels\n"
        "must stay on-device; a codec wins only a single tight uplink.",
        ha="left", va="center", color=GREY, fontsize=9.0, linespacing=1.3)

# ============================ BAND C: RESULTS ================================ #
ax.add_patch(FancyBboxPatch((40, 462), W - 80, 60, boxstyle="round,pad=2,rounding_size=12",
                            fc=TEAL, ec=TEAL, zorder=2))
banner = ("98.8% behavioral fidelity (5,000 COCO)      "
          "99.1% on VisDrone, no retuning      "
          "270 KB payload, zero added parameters")
ax.text(W / 2, 492, banner, ha="center", va="center", color="white",
        fontsize=12, fontweight="bold")

out = Path(__file__).resolve().parent / "paper" / "graphical_abstract_v2.png"
fig.savefig(out, dpi=200, facecolor="white")
print(f"[saved] {out}  ({W*2} x {H*2} px @ 200 dpi)")
