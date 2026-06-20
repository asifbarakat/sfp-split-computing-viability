#!/usr/bin/env python3
"""Figure: (a) single-stream latency vs bandwidth with the crossover; (b) decision flowchart."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

REPO = Path(__file__).resolve().parent
TEAL, GREY = "#1f7a8c", "#6b6b6b"
T_FULL, T_NH = 71.7, 39.4          # ms, measured cloud-split
P_SFP, P_JPEG = 700.0, 309.0       # KB


def tx_ms(payload_kb, b_mbps):
    return payload_kb * 1024 * 8 / (b_mbps * 1e6) * 1e3


def main():
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(11.0, 4.3), dpi=200,
                                   gridspec_kw={"width_ratios": [1.25, 1.0]})

    # ---- (a) single-stream latency vs bandwidth ----
    B = np.logspace(0, 3, 200)                       # 1 .. 1000 Mbps
    sfp = tx_ms(P_SFP, B) + T_NH
    jpg = tx_ms(P_JPEG, B) + T_FULL
    bstar = (P_SFP - P_JPEG) * 1024 * 8 / ((T_FULL - T_NH) / 1e3) / 1e6
    axA.loglog(B, sfp, color=TEAL, lw=2.2, label="SFP (700 KB + neck/head 39.4 ms)")
    axA.loglog(B, jpg, color=GREY, lw=2.2, ls="--", label="JPEG (309 KB + full 71.7 ms)")
    axA.axvline(bstar, color="#c0392b", lw=1.4, ls=":")
    # round the displayed crossover to the nearest 10 Mbps so the figure matches the
    # text's "approx 100 Mbps" (the precise value is 99.2 Mbps); the approx sign signals rounding.
    axA.text(bstar * 1.05, 4000, f"$B^\\star\\approx{round(bstar, -1):.0f}$ Mbps", color="#c0392b",
             fontsize=9, rotation=90, va="top")
    axA.text(2, 2.0, "codec wins\nsingle-stream", fontsize=8.5, color=GREY)
    axA.text(300, 2.0, "SFP wins", fontsize=8.5, color=TEAL, ha="right")
    axA.set_xlabel("Uplink bandwidth (Mbps, log)")
    axA.set_ylabel("Single-stream latency (ms, log)")
    axA.set_title("(a) Below $B^\\star$ a codec wins single-stream latency")
    axA.legend(loc="upper right", fontsize=8)
    axA.grid(True, which="both", ls=":", alpha=0.4)

    # ---- (b) decision flowchart ----
    axB.axis("off"); axB.set_xlim(0, 10); axB.set_ylim(0, 10)

    def box(x, y, w, h, text, fc):
        axB.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1,rounding_size=0.15",
                                     fc=fc, ec="#444", lw=1.2))
        axB.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=8.5, wrap=True)

    def arrow(x1, y1, x2, y2, lab="", lx=None, ly=None):
        axB.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="->",
                                      mutation_scale=12, color="#444", lw=1.2))
        if lab:
            axB.text(lx, ly, lab, fontsize=7.5, color="#444", fontweight="bold",
                     ha="center", va="center",
                     bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none"))

    box(3, 8.6, 4, 1.0, "Deployment", "#eaf3f5")
    box(2.2, 6.4, 5.6, 1.1, "Many cameras per server?\n(server-bound)", "#fff8e1")
    box(0.2, 4.2, 4.2, 1.1, "Pixels must not\nleave the device?", "#fff8e1")
    box(5.6, 4.2, 4.2, 1.1, "Single uplink the\nbinding constraint?", "#fff8e1")
    box(0.6, 1.6, 3.6, 1.2, "Feature-space\nSFP", TEAL)
    box(5.8, 1.6, 3.6, 1.2, "Pixel codec\n(JPEG/H.26x)", "#e0e0e0")
    arrow(5, 8.6, 5, 7.5)
    arrow(3.7, 6.4, 2.3, 5.3, "yes", lx=2.55, ly=6.0)
    arrow(6.3, 6.4, 7.7, 5.3, "no",  lx=7.45, ly=6.0)
    arrow(2.3, 4.2, 2.4, 2.8, "yes", lx=1.95, ly=3.5)
    arrow(7.7, 4.2, 7.6, 2.8, "yes", lx=8.05, ly=3.5)
    arrow(4.3, 4.55, 5.7, 2.8, "no",  lx=4.65, ly=3.5)
    axB.text(2.4, 1.15, "(also if privacy-restricted)", ha="center", fontsize=6.8, color=GREY)
    axB.set_title("(b) When to choose feature-space split computing", fontsize=10)

    out = REPO / "paper" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_fanout.{ext}", bbox_inches="tight", facecolor="white")
    print(f"[saved] paper/figures/fig_fanout.pdf (+png)  B*={bstar:.0f} Mbps")


if __name__ == "__main__":
    main()
