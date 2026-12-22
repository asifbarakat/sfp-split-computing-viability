"""Rebuild hardware and paired confidence interval plots from saved results."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

REPO = Path(__file__).resolve().parent
FIG_DIR = REPO / "generated" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 8.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 200,
    "savefig.dpi": 300,
})

C_BLUE = "#1d4ed8"
C_TEAL = "#0f766e"
C_ORANGE = "#d97706"
C_RED = "#dc2626"
C_SLATE = "#475569"
C_PURPLE = "#7c3aed"


def build_fig_multicam():
    import csv
    with (REPO/'generated'/'hardware'/'fleet.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    labels=[f"W{v['W']}  {v['mode']}  K={v['K']}" for v in rows]
    fig,axes=plt.subplots(1,3,figsize=(12,5),layout='constrained',sharey=True)
    for ax,(field,title) in zip(axes,[('new_mean_p95_ms','Mean trial p95 (ms)'),('worst_late_pct','Worst late rate (%)'),('server_dyn_J_if_pass','Server J/frame on passes')]):
        for i,v in enumerate(rows):
            if v[field]:
                val=float(v[field])
                ax.barh(i,val,color='#096d68' if v['all_pass']=='True' else '#b1452e')
                ax.annotate(f"{val:.3f}" if field.startswith('server') else f"{val:.2f}",(val,i),xytext=(3,0),textcoords='offset points',va='center',fontsize=8)
            else:
                ax.text(0.02,i,'excluded',va='center',color='#923c23')
        ax.set_title(title)
        ax.set_yticks(range(len(rows)),labels)
        ax.margins(x=.28)
    axes[0].invert_yaxis()
    axes[0].axvline(500,color='gray',ls='--')
    fig.suptitle("Sustained loopback replay at one frame per second per camera")
    fig.savefig(FIG_DIR/'fleet_audit.png',dpi=180)
    plt.close(fig)

def build_fig_latency_breakdown() -> None:
    hil_files = [
        ("b4_pi5_hil_bw_1mbit.json", "1 Mbps\n(+20ms)"),
        ("b4_pi5_hil_bw_5mbit.json", "5 Mbps\n(+20ms)"),
        ("b4_pi5_hil_bw_10mbit.json", "10 Mbps\n(+20ms)"),
        ("b4_pi5_hil_bw_30mbit.json", "30 Mbps\n(+20ms)"),
        ("b4_pi5_hil_bw_100mbit.json", "100 Mbps\n(+20ms)"),
        ("b4_pi5_hil_iot_1mbit_loss2.json", "IoT 1M\n+75ms/2%"),
    ]
    labels, j_tot, s6_tot, sd_tot, json_tot = [], [], [], [], []
    for fn, lbl in hil_files:
        p = json.loads((REPO / "pi5_results_from_pi" / fn).read_text(encoding="utf-8"))["paths"]
        labels.append(lbl)
        json_tot.append(p["full_edge_json"]["tx_plus_srv_mean_ms"])
        j_tot.append(p["jpeg_q75"]["tx_plus_srv_mean_ms"])
        s6_tot.append(p["sfp_6bpc_zstd"]["tx_plus_srv_mean_ms"])
        sd_tot.append(p["sfp_dense_int8"]["tx_plus_srv_mean_ms"])

    tc = json.loads((REPO / "pi5_results_from_pi" / "b4_pi5_hil_tls_compare.json").read_text(encoding="utf-8"))["summary"]
    tp = tc["paths"]
    for lbl, pref in [("LAN\nPlain", "plain_e2e_mean_ms"), ("LAN\nTLS 1.3", "tls13_e2e_mean_ms")]:
        labels.append(lbl)
        json_tot.append(tp["full_edge_json"][pref])
        j_tot.append(tp["jpeg_q75"][pref])
        s6_tot.append(tp["sfp_6bpc_zstd"][pref])
        sd_tot.append(tp["sfp_dense_int8"][pref])

    bo = json.loads((REPO / "pi5_results_from_pi" / "b4_pi5_blackout_netem_blackout.json").read_text(encoding="utf-8"))
    fifo, lifo = bo["fifo_bufferbloat"], bo["lifo_fresh"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.45), gridspec_kw={"width_ratios": [1.62, 1.0]})

    x = np.arange(len(labels))
    w = 0.20
    ax1.bar(x - 1.5 * w, json_tot, w, color=C_SLATE, label="Full-Edge JSON probe (0.14 KiB)")
    ax1.bar(x - 0.5 * w, j_tot, w, color=C_ORANGE, label="JPEG Q75 + Cloud (79.8 KiB)")
    ax1.bar(x + 0.5 * w, s6_tot, w, color=C_BLUE, label="SFP-6bPC-zstd (372–373 KiB)")
    ax1.bar(x + 1.5 * w, sd_tot, w, color=C_RED, alpha=0.85, label="SFP-Dense-INT8 (700.1 KiB)")

    ax1.set_yscale("log")
    ax1.set_ylim(4, 32000)
    ax1.axvline(4.5, color="#64748b", ls=":", lw=1.1)
    ax1.axvline(5.5, color="#64748b", ls=":", lw=1.1)

    for xi, v in zip(x, s6_tot):
        ax1.text(xi + 0.5 * w, v * 1.15, f"{v:,.0f}", ha="center", va="bottom",
                 fontsize=6.6, fontweight="bold", color=C_BLUE)

    hs_m = tc["tls_handshake_mean_ms"]
    hs_s = tc["tls_handshake_sd_ms"]
    ax1.annotate(f"Matched 4-sess. Wi-Fi:\nTLS 1.3 HS = {hs_m:.1f} $\\pm$ {hs_s:.1f} ms\n(Wi-Fi jitter dominates)",
                 xy=(7 + 0.5 * w, 210.0), xytext=(2.15, 2900),
                 fontsize=7.3, fontweight="bold", color=C_TEAL,
                 bbox=dict(boxstyle="round,pad=0.24", fc="#f0fdfa", ec=C_TEAL, lw=0.85),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.15, connectionstyle="arc3,rad=0.14"))

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.5)
    ax1.set_ylabel("Request-to-ACK Mean Latency (ms, log)")
    ax1.set_title("(a) Live Pi 5 $\\leftrightarrow$ Ubuntu HIL Sweep & Matched TLS 1.3")
    ax1.legend(loc="upper right", ncol=2, fontsize=7.1, frameon=True, facecolor="white", framealpha=0.92)

    metrics = ["Mean Age", "p95 Tail Age", "Last-10 Mean"]
    fifo_vals = [fifo["age_mean_ms"], fifo["age_p95_ms"], fifo["post_blackout_last10_mean_ms"]]
    lifo_vals = [lifo["age_mean_ms"], lifo["age_p95_ms"], lifo["post_blackout_last10_mean_ms"]]
    xb = np.arange(len(metrics))
    wb = 0.34
    b1 = ax2.bar(xb - wb / 2, fifo_vals, wb, color=C_RED, alpha=0.88,
                 label=f"Deep FIFO ($Q=128$; {fifo['frames_delivered']} deliv., {fifo['frames_pending_at_end']} pend.)")
    b2 = ax2.bar(xb + wb / 2, lifo_vals, wb, color=C_TEAL,
                 label=f"Latest-Frame ($Q=1$; {lifo['frames_delivered']} deliv., {lifo['frames_dropped_stale']} drop)")

    for rect in b1:
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 260, f"{h:,.0f}",
                 ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#991b1b")
    for rect in b2:
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 260, f"{h:,.0f}",
                 ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_TEAL)

    ratio_p95 = fifo["age_p95_ms"] / lifo["age_p95_ms"]
    ax2.annotate(f"${ratio_p95:.1f}\\times$ lower delivered\np95 age under 2 $\\times$ 3.0 s\nkernel tc/netem outages",
                 xy=(1 + wb / 2, 1850), xytext=(-0.42, 9200),
                 fontsize=7.6, fontweight="bold", color=C_TEAL,
                 bbox=dict(boxstyle="round,pad=0.25", fc="#f0fdfa", ec=C_TEAL, lw=0.9),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2, connectionstyle="arc3,rad=0.14"))

    ax2.set_xticks(xb)
    ax2.set_xticklabels(metrics, fontsize=8.2)
    ax2.set_ylim(0, 16200)
    ax2.set_ylabel("Delivered Frame Age (ms)")
    ax2.set_title("(b) Genuine Kernel tc/netem Outages (48 s, 4 FPS)")
    ax2.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout(pad=1.2)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig_latency_breakdown.{ext}", bbox_inches="tight", pad_inches=0.20)
    plt.close(fig)
    print("[saved] fig_latency_breakdown.{pdf,png}")


def build_fig_paired_bootstrap() -> None:
    p = REPO / "pi5_results" / "b3_paired_bootstrap_yolov8n.json"
    if not p.exists():
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    by_cm = {(r["contrast"], r["metric"]): r for r in d["intervals"]}
    metrics = [("AP50", "AP50"), ("AP50_95", "AP50–95"), ("AP_small", "Small"), ("AP_medium", "Medium"), ("AP_large", "Large")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.15))
    y = np.arange(len(metrics))
    for i, (mk, mlbl) in enumerate(metrics):
        rs = by_cm[("sfp-base", mk)]
        ra = by_cm[("ae-base", mk)]
        rd = by_cm[("sfp-ae", mk)]
        ax1.errorbar(rs["observed"], i - 0.14, xerr=[[rs["observed"] - rs["lower"]], [rs["upper"] - rs["observed"]]],
                     fmt="o", color=C_TEAL, lw=2.0, ms=6.0, capsize=3.5, label="SFP-6bPC − FP32" if i == 0 else None)
        ax1.errorbar(ra["observed"], i + 0.14, xerr=[[ra["observed"] - ra["lower"]], [ra["upper"] - ra["observed"]]],
                     fmt="s", color=C_ORANGE, lw=2.0, ms=5.8, capsize=3.5, label="Trained AE ($d=1$) − FP32" if i == 0 else None)
        ax2.errorbar(rd["observed"], i, xerr=[[rd["observed"] - rd["lower"]], [rd["upper"] - rd["observed"]]],
                     fmt="D", color=C_BLUE, lw=2.1, ms=6.0, capsize=3.5, label="SFP-6bPC − Trained AE" if i == 0 else None)

    for ax in (ax1, ax2):
        ax.axvline(0.0, color="#334155", ls="--", lw=1.2)
        ax.set_yticks(y)
        ax.set_yticklabels([m[1] for m in metrics], fontsize=8.8)
        ax.set_ylim(-0.6, 5.15)
        ax.invert_yaxis()
        ax.set_xlabel("Paired Difference in COCO AP (percentage points, 95% CI)")
    ax1.set_title("(a) Deviation from FP32 Baseline ($N=5{,}000$, $B=2{,}000$)")
    ax1.legend(loc="lower left", bbox_to_anchor=(0.01, 0.01), ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=7.6)
    ax2.set_title("(b) Direct Paired Advantage: SFP-6bPC minus Trained AE")
    ax2.legend(loc="lower right", bbox_to_anchor=(0.99, 0.01), frameon=True, facecolor="white", framealpha=0.95, fontsize=7.8)

    fig.tight_layout(pad=1.1)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig_paired_bootstrap.{ext}", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print("[saved] fig_paired_bootstrap.{pdf,png}")



if __name__ == "__main__":
    build_fig_multicam()
    build_fig_latency_breakdown()
    build_fig_paired_bootstrap()
