#!/usr/bin/env python3
"""Figure: sparsity threshold vs detection preservation."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent
TAU =       [0.00, 0.01, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.30, 0.50]
PRESERVE =  [99.7, 99.7, 99.5, 98.7, 98.8, 96.7, 93.1, 87.6, 27.2, 24.4]


def main():
    fig, ax = plt.subplots(figsize=(7.0, 4.4), dpi=200)
    ax.axvspan(0, 0.07, color="#e8f5e9", alpha=0.8, zorder=0)
    ax.axvspan(0.07, 0.20, color="#fff8e1", alpha=0.8, zorder=0)
    ax.axvspan(0.20, 0.52, color="#ffebee", alpha=0.8, zorder=0)
    ax.text(0.035, 14, "Safe", color="#2e7d32", fontsize=9, ha="center", fontweight="bold")
    ax.text(0.135, 14, "Marginal", color="#f9a825", fontsize=9, ha="center", fontweight="bold")
    ax.text(0.36, 14, "Collapse", color="#c0392b", fontsize=9, ha="center", fontweight="bold")

    ax.plot(TAU, PRESERVE, "o-", color="#1f7a8c", lw=2, ms=6, zorder=5)
    ax.scatter([0.05], [98.7], s=240, marker="*", color="#e07a2f", edgecolor="black",
               lw=0.8, zorder=6)
    ax.annotate("deployed $\\tau=0.05$ (98.7%)", xy=(0.05, 98.7), xytext=(0.255, 91),
                textcoords="data", fontsize=8.5, color="#e07a2f", fontweight="bold",
                ha="left", va="center",
                arrowprops=dict(arrowstyle="->", color="#e07a2f", lw=1.1))

    ax.set_xlabel("Sparsity threshold $\\tau$")
    ax.set_ylabel("Detection preservation (%)")
    ax.set_title("Preservation is flat through the safe zone, then collapses past $\\tau=0.30$")
    ax.set_xlim(-0.01, 0.52)
    ax.set_ylim(10, 103)
    ax.grid(True, ls=":", alpha=0.45)

    out = REPO / "paper" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_sweep.{ext}", bbox_inches="tight", facecolor="white")
    print("[saved] paper/figures/fig_sweep.pdf (+png)")


if __name__ == "__main__":
    main()
