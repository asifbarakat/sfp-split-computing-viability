#!/usr/bin/env python3
"""
make_pareto.py -- Rate-distortion(-compute) Pareto for the learned-compression comparison.

Reads the newest train_sfp_autoencoder_*.json (payload + behavioral fidelity for the
learned conv autoencoder, the zero-parameter SFP point, and a JPEG curve, all on the same
eval set) and draws a Pareto figure:

    x = transmitted payload (KB, log scale)
    y = behavioral fidelity (%)
    annotation = edge-side cost (encoder RAM now; encoder latency overlaid once the Pi
                 session JSON exists).

The depth-1 autoencoder is shown for the rate-distortion frontier (cleanest); the depth
1/2/3 compute-tax comparison lives in the compute-tax table (measured on the Pi).

Output: paper/figures/fig_pareto.pdf (+ .png)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent
TEAL, ORANGE, GREY = "#1f7a8c", "#e07a2f", "#6b6b6b"


def newest(pattern):
    files = sorted((REPO / "pi5_results").glob(pattern))
    return files[-1] if files else None


def load_results(path):
    return json.loads(path.read_text())["results"]


def main():
    tpath = newest("train_sfp_autoencoder_*.json")
    if not tpath:
        raise SystemExit("no train_sfp_autoencoder_*.json found -- run train_sfp_autoencoder.py")
    r = load_results(tpath)

    sfp = r["sfp_point"]
    learned = [e for e in r["learned"] if e["depth"] == 1]        # depth-1 frontier
    learned.sort(key=lambda e: e["payload_kb"])
    jpeg = sorted(r["jpeg_curve"], key=lambda e: e["payload_kb"])

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)

    # JPEG (pixel-space reference)
    ax.plot([e["payload_kb"] for e in jpeg], [e["fidelity_pct"] for e in jpeg],
            "s--", color=GREY, lw=1.6, ms=7, label="JPEG (pixel-space)")

    # Learned AE (depth-1)
    ax.plot([e["payload_kb"] for e in learned], [e["fidelity_pct"] for e in learned],
            "o-", color=ORANGE, lw=1.8, ms=9, label="Learned AE (feature-MSE, edge encoder)")
    for e in learned:
        ax.annotate(f"{e['enc_ram_kb']:.0f} KB enc.", (e["payload_kb"], e["fidelity_pct"]),
                    textcoords="offset points", xytext=(6, -12), fontsize=7.5, color=ORANGE)

    # Task-aware (detection-distilled) AE, if its log exists
    tapath = newest("train_taskaware_ae_*.json")
    if tapath:
        ta = load_results(tapath)["taskaware"]
        ta.sort(key=lambda e: e["payload_kb"])
        ax.plot([e["payload_kb"] for e in ta], [e["fidelity_pct"] for e in ta],
                "D-", color="#2e7d32", lw=1.8, ms=8,
                label="Learned AE (task-aware distill)")

    # SFP zero-parameter operating point
    ax.scatter([sfp["payload_kb"]], [sfp["fidelity_pct"]], marker="*", s=420,
               color=TEAL, edgecolor="black", lw=0.7, zorder=5,
               label="SFP (ours, zero-parameter)")
    ax.annotate("0 params, no learned encoder", (sfp["payload_kb"], sfp["fidelity_pct"]),
                textcoords="offset points", xytext=(-150, -10), fontsize=8.5,
                color=TEAL, fontweight="bold")

    ax.set_xscale("log")
    ax.set_xlabel("Transmitted payload (KB, log scale)")
    ax.set_ylabel("Behavioral fidelity (%)")
    ax.set_title(f"Rate–distortion frontier on COCO val2017 (n={r['n_eval']})")
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.95)
    ax.set_ylim(min(20, min(e["fidelity_pct"] for e in jpeg) - 5), 102)

    note = ("Edge cost annotated as encoder parameter RAM; the SFP point adds no edge "
            "parameters. Encoder latency on ARM is reported in the compute-tax table.")
    fig.text(0.5, -0.02, note, ha="center", fontsize=7, color=GREY, wrap=True)

    out_dir = REPO / "paper" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig_pareto.{ext}", bbox_inches="tight", facecolor="white")
    print(f"[saved] paper/figures/fig_pareto.pdf (+png)  source: {tpath.name}")


if __name__ == "__main__":
    main()
