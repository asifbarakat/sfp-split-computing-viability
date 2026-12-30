#!/usr/bin/env python3
"""
make_pareto.py — Unified Rate-Distortion-Compute Frontier & Domain-Shift Coupling (B3 v3)
==========================================================================================
Reads strictly from verified v3 JSON logs (zero val2017 leakage, matched 640 LetterBox):
  - pi5_results/e2e_coco_yolov8n.json    (Zero-parameter SFP frontier, N=5,000)
  - pi5_results/b3_streaming_ae.json     (Clean 10k train2017 streaming AE + VisDrone shift)
  - pi5_results/b3_unified_codecs.json   (Unified JPEG, All-Intra H.264, All-Intra H.265)
  - pi5_results/b3_blind_visdrone.json   (Blind VisDrone-test-dev zero-retuning SFP)

Emits: generated/figures/fig_pareto.pdf (+ .png, 300 DPI)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent
RES = REPO / "pi5_results"
OUT_DIR = REPO / "generated" / "figures"


def main() -> None:
    d_sfp = json.loads((RES / "e2e_coco_yolov8n.json").read_text(encoding="utf-8"))
    d_ae = json.loads((RES / "b3_streaming_ae.json").read_text(encoding="utf-8"))
    d_cod = json.loads((RES / "b3_unified_codecs.json").read_text(encoding="utf-8"))
    d_vd = json.loads((RES / "b3_blind_visdrone.json").read_text(encoding="utf-8"))
    d_m = json.loads((RES / "b3_matched.json").read_text(encoding="utf-8"))
    wire_m = {(r["dataset"], r["path"]): r for r in d_m["wire"]}
    vd_ag = {r["path"]: r for r in d_m["agreement"]}

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9.0,
        "axes.titlesize": 9.8,
        "axes.labelsize": 9.2,
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, 4.4), dpi=240, gridspec_kw={"width_ratios": [1.55, 1.0]}
    )

    # ── Panel (a): Unified Rate-Distortion-Compute Frontier (Matched 640 LB) ──
    # 1. Unified Pixel Codecs (JPEG, H.264, H.265)
    sw = d_cod["codec_sweep"]
    jpeg_pts = [(sw[k]["mean_kib"], sw[k]["operational_conf025"]["micro_f1"] * 100.0)
                for k in ("jpeg_q15", "jpeg_q30", "jpeg_q50", "jpeg_q75", "jpeg_q85")]
    h264_pts = [(sw[k]["mean_kib"], sw[k]["operational_conf025"]["micro_f1"] * 100.0)
                for k in ("h264_crf34", "h264_crf30", "h264_crf24", "h264_crf18")]
    h265_pts = [(sw[k]["mean_kib"], sw[k]["operational_conf025"]["micro_f1"] * 100.0)
                for k in ("h265_crf34", "h265_crf30", "h265_crf24", "h265_crf18")]

    ax1.plot([p[0] for p in jpeg_pts], [p[1] for p in jpeg_pts], "s--", color="#546E7A",
             lw=1.5, ms=5.2, label="JPEG Q15–Q85 (pixel-space)")
    ax1.plot([p[0] for p in h264_pts], [p[1] for p in h264_pts], "^:", color="#78909C",
             lw=1.4, ms=5.2, label="H.264 All-Intra CRF 34–18")
    ax1.plot([p[0] for p in h265_pts], [p[1] for p in h265_pts], "v-.", color="#37474F",
             lw=1.5, ms=5.2, label="H.265 All-Intra CRF 34–18 (107 ms enc)")

    # 2. Clean 10k Streaming Learned AEs (zstd-3 wire bytes, depth=1 frontier)
    fm = d_ae["frontier_models"]
    mse_d1 = sorted([r for r in fm if r["objective"] == "mse" and r["depth"] == 1], key=lambda x: x["zstd3_wire_kib"])
    tsk_d1 = sorted([r for r in fm if r["objective"] == "task" and r["depth"] == 1], key=lambda x: x["zstd3_wire_kib"])

    ax1.plot([r["zstd3_wire_kib"] for r in mse_d1], [r["operational_conf025"]["micro_f1"] * 100.0 for r in mse_d1],
             "o-", color="#D97706", lw=1.8, ms=6.2, label="Learned AE: MSE (10k train, 0.4–1.5 MiB)")
    ax1.plot([r["zstd3_wire_kib"] for r in tsk_d1], [r["operational_conf025"]["micro_f1"] * 100.0 for r in tsk_d1],
             "D-", color="#15803D", lw=2.0, ms=6.2, label="Learned AE: Task-Aware (10k train, 0.4–1.5 MiB)")

    # Annotate AE edge RAM cleanly without overlap
    ax1.annotate("AE sweep\n89.9% F1", (tsk_d1[-1]["zstd3_wire_kib"], tsk_d1[-1]["operational_conf025"]["micro_f1"] * 100.0),
                 textcoords="offset points", xytext=(8, -18), fontsize=7.6, color="#15803D", fontweight="bold")

    # 3. Zero-Parameter SFP Frontier (full N=5,000 COCO val2017 wire for 4bPC/6bPC)
    sfp_keys = [("sfp_4bpc_zstd", "SFP-4bPC\n(191 KiB)"), ("sfp_mixed_864", ""), ("sfp_6bpc_zstd", "SFP-6bPC-zstd\n(299 KiB, Rec.)"), ("sfp_dense_int8", "Dense-INT8\n(512 KiB)")]
    wire_override = {"sfp_4bpc_zstd": wire_m["coco", "s4"]["mean_KiB"], "sfp_6bpc_zstd": wire_m["coco", "s6"]["mean_KiB"]}
    sfp_x = [wire_override.get(k, d_sfp["modes"][k]["mean_wire_kib"]) for k, _ in sfp_keys]
    sfp_y = [d_sfp["modes"][k]["operational_conf025"]["micro_f1"] * 100.0 for k, _ in sfp_keys]
    ax1.plot(sfp_x, sfp_y, "-", color="#0F766E", lw=2.2, zorder=4)
    ax1.scatter(sfp_x, sfp_y, marker="*", s=[190, 140, 270, 170], color="#0F766E",
                edgecolor="black", lw=0.7, zorder=5, label="Zero-Parameter SFP (0 B extra params)")

    ax1.annotate("SFP-4bPC (191 KiB)\n97.3% F1, 0 B extra", (sfp_x[0], sfp_y[0]),
                 textcoords="offset points", xytext=(-135, -3), fontsize=7.6, color="#0F766E", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#0F766E", lw=0.9))
    ax1.annotate("SFP-6bPC-zstd\n(299 KiB, 99.1% F1)", (sfp_x[2], sfp_y[2]),
                 textcoords="offset points", xytext=(-24, -30), fontsize=7.8, color="#0F766E", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#0F766E", lw=0.9))

    ax1.set_xscale("log")
    ax1.set_xticks([10, 20, 50, 100, 200, 300, 500])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlim(5.5, 660)
    ax1.set_ylim(46, 102.5)
    ax1.set_xlabel("Transmitted Wire Payload (KiB, log scale — matched 640 LetterBox)")
    ax1.set_ylabel("Detection Preservation — Micro $F_1$ (%)")
    ax1.set_title("(a) Rate–Distortion–Compute Frontier (COCO val2017)", fontweight="bold")
    ax1.set_axisbelow(True)
    ax1.grid(True, which="major", ls=":", alpha=0.5, zorder=0)
    ax1.legend(loc="lower right", fontsize=7.3, framealpha=0.95)

    # ── Panel (b): Matched Cross-Domain Transfer (COCO N=5,000 -> VisDrone N=1,610) ──
    methods = ["SFP-6bPC-zstd\n(0 B extra)", "SFP-4bPC-zstd\n(0 B extra)", "Frozen Task AE\n(1.5 MiB enc.)"]
    coco_f1 = [
        d_sfp["modes"]["sfp_6bpc_zstd"]["operational_conf025"]["micro_f1"] * 100.0,
        d_sfp["modes"]["sfp_4bpc_zstd"]["operational_conf025"]["micro_f1"] * 100.0,
        d_ae["headline_full_5000_coco"]["operational_conf025"]["micro_f1"] * 100.0,
    ]
    vd_f1 = [
        vd_ag["s6"]["F1"] * 100.0,
        vd_ag["s4"]["F1"] * 100.0,
        vd_ag["ae"]["F1"] * 100.0,
    ]
    ae_drop = vd_f1[2] - coco_f1[2]

    x = np.arange(len(methods))
    w = 0.34
    ax2.set_axisbelow(True)
    ax2.grid(True, axis="y", ls=":", alpha=0.5, zorder=0)
    b1 = ax2.bar(x - w / 2, coco_f1, width=w, color="#1F7A8C", edgecolor="black", lw=0.6, zorder=3, label="COCO val2017 (N=5,000)")
    b2 = ax2.bar(x + w / 2, vd_f1, width=w, color="#C0392B", edgecolor="black", lw=0.6, alpha=0.92, zorder=3, label="VisDrone test-dev (N=1,610)")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%",
                     ha="center", va="bottom", fontsize=7.8, fontweight="bold", zorder=4)

    ax2.annotate(f"\u2212{abs(ae_drop):.1f} pts F1\n(\u22122.86 pp AP50\nvs VisDrone FP32)", xy=(2 + w / 2, vd_f1[2] + 4.4), xytext=(1.94, 96.4),
                 fontsize=6.8, color="#B71C1C", fontweight="bold", ha="center", zorder=5,
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="#FDEDEC", edgecolor="#C0392B", lw=0.8),
                 arrowprops=dict(arrowstyle="->", color="#B71C1C", lw=1.1))

    ax2.set_xticks(x)
    ax2.set_xticklabels(methods, fontsize=8.0)
    ax2.set_ylim(50, 117)
    ax2.set_yticks([50, 60, 70, 80, 90, 100])
    ax2.set_ylabel("Micro $F_1$ (%)")
    ax2.set_title("(b) Matched Cross-Domain Transfer", fontweight="bold")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2, fontsize=7.2,
               frameon=True, facecolor="white", framealpha=0.96, columnspacing=1.0, handletextpad=0.5)

    fig.tight_layout(w_pad=1.6)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig_pareto.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[saved] {OUT_DIR / 'fig_pareto.pdf'} (+ .png)")


if __name__ == "__main__":
    main()
