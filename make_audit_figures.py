#!/usr/bin/env python3
"""Headline figure for the split-feasibility audit: parameter count is a weak predictor of split
payload; the high-resolution (stride-8) channel width is a strong, spec-computable one. Reads
pi5_results/audit_full.json. Output: paper/figures/fig_audit.pdf (+png).
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent
TEAL, RED, GREY = "#1f7a8c", "#c0392b", "#6b6b6b"
BUDGET_KB = 1024  # 1 MB


def loglog_r2(x, y):
    lx, ly = np.log10(x), np.log10(y)
    yh = np.polyval(np.polyfit(lx, ly, 1), lx)
    return 1 - ((ly - yh) ** 2).sum() / ((ly - ly.mean()) ** 2).sum()


def main():
    d = json.loads((REPO / "pi5_results" / "audit_full.json").read_text())
    bb = [r for r in d["rows"] if r["kind"] == "backbone" and r["stride8_ch"]]
    params = np.array([r["params_M"] for r in bb])
    s8 = np.array([r["stride8_ch"] for r in bb])
    pay = np.array([r["payload_kb_640"] for r in bb])
    fit = np.array([r["verdict_640"]["1MB_IoT"] for r in bb])

    fig, (axp, axc) = plt.subplots(1, 2, figsize=(9.6, 4.3), dpi=200, sharey=True)

    def panel(ax, x, xlabel, r2):
        ax.scatter(x[fit], pay[fit], s=22, c=TEAL, alpha=0.8, edgecolor="none", label="fits 1 MB")
        ax.scatter(x[~fit], pay[~fit], s=22, c=RED, alpha=0.8, edgecolor="none", label="exceeds 1 MB")
        lx = np.log10(x); b = np.polyfit(lx, np.log10(pay), 1)
        xs = np.logspace(lx.min(), lx.max(), 50)
        ax.plot(xs, 10 ** np.polyval(b, np.log10(xs)), color=GREY, lw=1.4, ls="--")
        ax.axhline(BUDGET_KB, color="#2e7d32", lw=1.2, ls=":")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(xlabel); ax.grid(True, which="both", ls=":", alpha=0.4)
        ax.text(0.04, 0.93, f"$R^2={r2:.2f}$", transform=ax.transAxes, fontsize=12,
                fontweight="bold", va="top")

    panel(axp, params, "Parameters (M, log)", loglog_r2(params, pay))
    panel(axc, s8, "Stride-8 channel width (log)", loglog_r2(s8, pay))
    axp.set_ylabel("Split payload @640 (KB, log)")
    axp.set_title("(a) Parameters: weak predictor")
    axc.set_title("(b) High-res channel width: strong, spec-computable")
    axp.text(BUDGET_KB and 1.05 * params.min(), BUDGET_KB * 1.15, "1 MB budget",
             color="#2e7d32", fontsize=8, fontweight="bold")
    axp.legend(loc="lower right", fontsize=8, framealpha=0.95)
    # annotate the headline counterexample
    for r, lab, dx in [(next(r for r in bb if r["model"] == "resnet18"), "resnet18\n(11M, fails)", (10, -28)),
                       (next((r for r in bb if r["model"] == "tf_efficientnetv2_m"), None),
                        "effnetv2-m\n(52M, fits)", (-10, 24))]:
        if r:
            axp.annotate(lab, (r["params_M"], r["payload_kb_640"]), textcoords="offset points",
                         xytext=dx, fontsize=7, color="#333",
                         arrowprops=dict(arrowstyle="->", color="#333", lw=0.8))

    out = REPO / "paper" / "figures"; out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_audit.{ext}", bbox_inches="tight", facecolor="white")
    print(f"[saved] paper/figures/fig_audit.pdf  N={len(bb)} backbones  "
          f"R2_params={loglog_r2(params,pay):.2f}  R2_s8={loglog_r2(s8,pay):.2f}")


if __name__ == "__main__":
    main()
