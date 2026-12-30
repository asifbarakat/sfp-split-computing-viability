#!/usr/bin/env python3
"""
make_params_payload.py — Edge-Backbone Parameters vs. Verified SFP Wire Payload (B2 / R4.3)
Reads verified programmatic measurements from pi5_results/b0_model_geometry.json (zero hardcoded
guesses, log-log axes eliminating all label collisions).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter

REPO = Path(__file__).resolve().parent
B0_PATH = REPO / "pi5_results" / "b0_model_geometry.json"
OUT_DIR = REPO / "generated" / "figures"

TEAL = "#1f7a8c"
GREEN = "#15803d"
ORANGE = "#d97706"
RED = "#c0392b"
GREY = "#6b7280"
BUDGET_KIB = 1024.0


def main() -> None:
    b0 = json.loads(B0_PATH.read_text(encoding="utf-8"))
    by_name = {m["name"]: m for m in b0["models"]}

    # Plot EDGE-BACKBONE parameters vs Verified Dense INT8 wire payload @ 640x640 (with 6bPC-zstd drop-arrow for YOLO11n!)
    # (label, edge_params_M, dense_kib_640, zstd_kib_640, color, marker, dx, dy, ha)
    pts = [
        ("YOLOv8n", by_name["YOLOv8n"]["edge_params"] / 1e6,
         by_name["YOLOv8n"]["canonical_640"]["sfp_dense_int8_wire_kib"],
         by_name["YOLOv8n"]["canonical_640"]["sfp_6bpc_zstd_wire_kib"], TEAL, "*", -8, 12, "right"),
        ("YOLOv5nu\n(pre-Up)", by_name["YOLOv5nu (pre-Upsample [4,6,10])"]["edge_params"] / 1e6,
         by_name["YOLOv5nu (pre-Upsample [4,6,10])"]["canonical_640"]["sfp_dense_int8_wire_kib"],
         by_name["YOLOv5nu (pre-Upsample [4,6,10])"]["canonical_640"]["sfp_6bpc_zstd_wire_kib"], TEAL, "*", -10, -14, "right"),
        ("YOLO11n / 26n", by_name["YOLO11n"]["edge_params"] / 1e6,
         by_name["YOLO11n"]["canonical_640"]["sfp_dense_int8_wire_kib"],
         by_name["YOLO11n"]["canonical_640"]["sfp_6bpc_zstd_wire_kib"], ORANGE, "D", 10, 8, "left"),
        ("EfficientDet-D0\n(BiFPN)", by_name["EfficientDet-D0"]["edge_params"] / 1e6,
         by_name["EfficientDet-D0"]["controlled_640"]["sfp_dense_int8_wire_kib"],
         by_name["EfficientDet-D0"]["controlled_640"]["sfp_6bpc_zstd_wire_kib"], TEAL, "*", 10, -6, "left"),
        ("Faster R-CNN-MNv3\n(2.95M edge / 19.4M tot)", by_name["Faster R-CNN-MobileNetV3-Large-FPN"]["edge_params"] / 1e6,
         by_name["Faster R-CNN-MobileNetV3-Large-FPN"]["controlled_640_square"]["sfp_dense_int8_wire_kib"],
         by_name["Faster R-CNN-MobileNetV3-Large-FPN"]["controlled_640_square"]["sfp_6bpc_zstd_wire_kib"], TEAL, "*", 10, -12, "left"),
        # Spec-sheet reference models from Table 1 (total parameters, marked with *)
        ("NanoDet-Plus-m*\n(1.2M tot)", 1.20, 1270.0, None, ORANGE, "o", -8, 12, "right"),
        ("PP-YOLOE-s*\n(7.9M tot)", 7.90, 1400.0, None, ORANGE, "o", 10, 4, "left"),
        ("RetinaNet-R50\n(3-lvl C3-C5)", by_name["RetinaNet-R50-FPN"]["edge_params"] / 1e6,
         by_name["RetinaNet-R50-FPN"]["controlled_640_square"]["sfp_dense_int8_wire_kib"], None, RED, "s", -10, -10, "right"),
        ("Faster R-CNN-R50\n(4-lvl C2-C5)", by_name["Faster R-CNN-R50-FPN"]["edge_params"] / 1e6,
         by_name["Faster R-CNN-R50-FPN"]["controlled_640_square"]["sfp_dense_int8_wire_kib"], None, RED, "s", -10, 4, "right"),
    ]

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9})
    fig, ax = plt.subplots(figsize=(8.2, 4.7), dpi=220)

    ax.axhspan(200, BUDGET_KIB, color="#ecfdf5", alpha=0.85, zorder=0)
    ax.axhline(BUDGET_KIB, color=GREEN, ls="--", lw=1.3, zorder=1)
    ax.text(33.0, BUDGET_KIB * 1.09, "1 MiB (1,024 KiB) split budget",
            color=GREEN, fontsize=8.3, ha="right", va="bottom", fontweight="bold")

    for name, pm, dense_kb, zstd_kb, col, mk, dx, dy, ha in pts:
        sz = 190 if mk == "*" else (44 if mk == "D" else 76)
        ax.scatter([pm], [dense_kb], s=sz, color=col, marker=mk, edgecolor="#111", lw=0.75, zorder=5)
        ax.annotate(
            name, (pm, dense_kb), textcoords="offset points", xytext=(dx, dy),
            fontsize=7.9, color=col if col != ORANGE else "#b45309", ha=ha,
            fontweight="bold" if mk == "*" else "normal",
            arrowprops=dict(arrowstyle="-", color="#9ca3af", lw=0.6) if (abs(dx) > 9 or abs(dy) > 10) and name != "YOLOv8n" else None,
        )
        # Show 6bPC-zstd operating point for YOLO11n crossing under 1 MiB!
        if name == "YOLO11n / 26n" and zstd_kb is not None:
            ax.scatter([pm], [zstd_kb], s=52, facecolors="white", edgecolors=TEAL, marker="D", lw=1.4, zorder=6)
            ax.annotate(
                "", xy=(pm, zstd_kb * 1.055), xytext=(pm, dense_kb * 0.945),
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.15, ls=":"), zorder=4,
            )
            ax.annotate(
                f"YOLO11n 6bPC-zstd\n({zstd_kb:.0f} KiB @ $640^2$)",
                (pm, zstd_kb), textcoords="offset points", xytext=(-10, -24),
                fontsize=7.3, color=TEAL, ha="right", style="italic",
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.7),
            )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(FixedLocator([0.8, 1, 2, 3, 5, 10, 20, 35]))
    ax.xaxis.set_major_formatter(FixedFormatter(["0.8", "1", "2", "3", "5", "10", "20", "35"]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(FixedLocator([256, 512, 1024, 2048, 4096, 8192, 16384]))
    ax.yaxis.set_major_formatter(FixedFormatter(["256", "512", "1k", "2k", "4k", "8k", "16k"]))
    ax.yaxis.set_minor_formatter(NullFormatter())

    ax.set_xlim(0.55, 36.0)
    ax.set_ylim(280, 19000)
    ax.set_xlabel("Edge-Backbone Parameters (M, log scale)")
    ax.set_ylabel("Dense INT8 Wire Payload @ $640^2$ (KiB, log scale)")
    ax.set_title("Multi-Family Detector Screen: Edge Parameters vs. Split Payload ($640^2$)", fontweight="bold")
    ax.set_axisbelow(True)
    ax.grid(True, which="major", ls=":", alpha=0.45, zorder=0)

    # Custom legend
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="*", color="w", markerfacecolor=TEAL, markeredgecolor="#111", markersize=11, label="Dense INT8 fits (\u22641 MiB)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=ORANGE, markeredgecolor="#111", markersize=7, label="Over 1 MiB dense (YOLO11n fits via 6bPC-zstd)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=ORANGE, markeredgecolor="#111", markersize=7, label="*Spec-only refs plotted at total params"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=RED, markeredgecolor="#111", markersize=7, label="Feature explosion (ResNet-50 FPN)"),
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=7.6, framealpha=0.95)

    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig_params_payload.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[saved] {OUT_DIR / 'fig_params_payload.pdf'} (+ .png)")


if __name__ == "__main__":
    main()
