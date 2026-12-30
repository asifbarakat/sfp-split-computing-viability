"""Rebuild the four hardware and paired comparison figures."""
from __future__ import annotations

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


def build_fig_multicam() -> None:
    d_fine = json.loads((REPO / "pi5_results" / "b5_ubuntu_multicam_fine.json").read_text(encoding="utf-8"))["rows"]

    order = [
        ("W4_Pcores", "full_jpeg", 24, "W4 JPEG75 K=24"),
        ("W4_Pcores", "full_jpeg", 26, "W4 JPEG75 K=26"),
        ("W4_Pcores", "full_jpeg", 28, "W4 JPEG75 K=28"),
        ("W4_Pcores", "sfp_6bpc_zstd", 24, "W4 SFP K=24"),
        ("W4_Pcores", "sfp_6bpc_zstd", 48, "W4 SFP K=48"),
        ("W4_Pcores", "sfp_6bpc_zstd", 50, "W4 SFP K=50"),
        ("W8_4P4E", "full_jpeg", 32, "W8 JPEG75 K=32"),
        ("W8_4P4E", "full_jpeg", 34, "W8 JPEG75 K=34"),
        ("W8_4P4E", "sfp_6bpc_zstd", 32, "W8 SFP K=32"),
        ("W8_4P4E", "sfp_6bpc_zstd", 64, "W8 SFP K=64"),
    ]
    by_key = {(r["profile"], r["mode"], int(r["K_cameras"])): r for r in d_fine}

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, 4.75), sharey=True, gridspec_kw={"width_ratios": [1.18, 1.0]}
    )

    y_pos = np.arange(len(order))
    ylabels = []
    ax1.set_axisbelow(True)
    ax2.set_axisbelow(True)
    for i, (prof, mode, k_val, lbl) in enumerate(order):
        r = by_key[(prof, mode, k_val)]
        ylabels.append(lbl)
        col = C_ORANGE if mode == "full_jpeg" else C_TEAL
        is_pass = float(r["sla_500ms_drop_pct"]) == 0.0
        mk = "o" if is_pass else "x"
        for j, t in enumerate(r["trials"]):
            svc_ms = float(t["decode_dequant_mean_ms"]) + float(t["dnn_nms_mean_ms"])
            rho = (k_val * float(t["fps_per_cam"]) * svc_ms / 1000.0) / float(t["workers"])
            ax1.scatter(rho, i + (j - 1) * 0.24, color=col, s=13 if is_pass else 26, marker=mk,
                        linewidths=0.35 if is_pass else 1.35, zorder=4)
        p95 = float(r["server_total_p95_ms"])
        ax2.scatter(p95, i, color=col, s=44, marker=mk, linewidths=1.5 if not is_pass else 0.7, zorder=4)
        if 300.0 <= p95 < 500.0:
            ax2.annotate(
                f"{p95:,.1f}", (p95, i), xytext=(-7, 0), textcoords="offset points",
                va="center", ha="right", fontsize=8.0,
                fontweight="bold" if is_pass else "normal", color=col, zorder=5,
            )
        else:
            ax2.annotate(
                f"{p95:,.1f}", (p95, i), xytext=(7, 0), textcoords="offset points",
                va="center", ha="left", fontsize=8.0,
                fontweight="bold" if is_pass else "normal", color=col, zorder=5,
            )

    ax1.axvline(1.0, color="#0f172a", ls="--", lw=1.35, zorder=3, label="Saturation bound $\\rho = 1.0$")
    ax1.axvspan(1.0, 1.18, color="#fee2e2", alpha=0.28, zorder=0)
    ax1.scatter([], [], color=C_SLATE, marker="o", s=26, label="Zero SLA misses (18/18 trials $\\rho < 1$)")
    ax1.scatter([], [], color=C_SLATE, marker="x", s=34, linewidths=1.4, label="SLA misses (12/12 trials $\\rho > 1$)")
    ax1.annotate("$W=4$ highest passes:\n48 vs. 26 ($1.85\\times$)", xy=(0.9754, 4.0), xytext=(0.48, 4.15),
                 fontsize=7.9, fontweight="bold", color=C_TEAL,
                 bbox=dict(boxstyle="round,pad=0.22", fc="#f0fdfa", ec=C_TEAL, lw=0.85),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.15, shrinkB=7))
    ax1.annotate("Matched $W=8, K=32$:\n$\\rho=0.465$ vs. $0.940$\n($-53.3\\%$ p95, $-26.0\\%$ srv J)",
                 xy=(0.4757, 8.0), xytext=(0.56, 7.65),
                 fontsize=7.5, fontweight="bold", color=C_BLUE,
                 bbox=dict(boxstyle="round,pad=0.22", fc="#eff6ff", ec=C_BLUE, lw=0.85),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1, shrinkB=7))

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(ylabels, fontsize=8.4)
    ax1.set_ylim(len(order) - 0.55, -0.55)
    ax1.set_xlim(0.32, 1.18)
    ax1.set_xlabel("Offered Worker Demand $\\rho = K f \\bar{S} / W$ (3 $\\times$ 30 s trials)")
    ax1.set_title("(a) Sustained Worker Utilization & Saturation Bound")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.4)

    ax2.axvline(500.0, color="#0f172a", ls=":", lw=1.45, zorder=3, label="500 ms SLA deadline")
    ax2.axvspan(500.0, 12000.0, color="#fee2e2", alpha=0.28, zorder=0)
    ax2.set_xscale("log")
    ax2.set_xlim(45, 11500)
    ax2.tick_params(axis="y", labelleft=False)
    ax2.set_xlabel("Mean of Three Trial p95 Server Latencies (ms, log)")
    ax2.set_title("(b) Server p95 Tail Latency (Sustained 3 $\\times$ 30 s)")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.6)

    fig.tight_layout(pad=1.1)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig_multicam_scale.{ext}", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print("[saved] fig_multicam_scale.{pdf,png}")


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
    ax1.set_axisbelow(True)
    ax1.grid(True, axis="y", ls="--", alpha=0.25, zorder=0)
    ax1.grid(True, axis="x", ls="--", alpha=0.20, zorder=0)
    ax1.bar(x - 1.5 * w, json_tot, w, color=C_SLATE, zorder=3, label="Full-Edge JSON probe (0.14 KiB)")
    ax1.bar(x - 0.5 * w, j_tot, w, color=C_ORANGE, zorder=3, label="JPEG Q75 + Cloud (79.8 KiB)")
    ax1.bar(x + 0.5 * w, s6_tot, w, color=C_BLUE, zorder=3, label="SFP-6bPC-zstd (372–373 KiB)")
    ax1.bar(x + 1.5 * w, sd_tot, w, color=C_RED, alpha=0.90, zorder=3, label="SFP-Dense-INT8 (700.1 KiB)")

    ax1.set_yscale("log")
    ax1.set_ylim(4, 32000)
    ax1.axvline(4.5, color="#64748b", ls=":", lw=1.1, zorder=2)
    ax1.axvline(5.5, color="#64748b", ls=":", lw=1.1, zorder=2)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.5)
    ax1.set_ylabel("Request-to-ACK Mean Latency (ms, log)")
    ax1.set_title("(a) Live Pi 5 $\\leftrightarrow$ Ubuntu HIL Sweep & Matched TLS 1.3")
    ax1.legend(loc="upper right", ncol=2, fontsize=7.1, frameon=True, facecolor="white", framealpha=0.94)

    metrics = ["Mean Age", "p95 Tail Age", "Last-10 Mean"]
    fifo_vals = [fifo["age_mean_ms"], fifo["age_p95_ms"], fifo["post_blackout_last10_mean_ms"]]
    lifo_vals = [lifo["age_mean_ms"], lifo["age_p95_ms"], lifo["post_blackout_last10_mean_ms"]]
    xb = np.arange(len(metrics))
    wb = 0.34
    ax2.set_axisbelow(True)
    ax2.grid(True, axis="y", ls="--", alpha=0.25, zorder=0)
    ax2.grid(True, axis="x", ls="--", alpha=0.20, zorder=0)
    b1 = ax2.bar(xb - wb / 2, fifo_vals, wb, color=C_RED, alpha=0.92, zorder=3,
                 label=f"Deep FIFO ($Q=128$; {fifo['frames_delivered']} deliv., {fifo['frames_pending_at_end']} pend.)")
    b2 = ax2.bar(xb + wb / 2, lifo_vals, wb, color=C_TEAL, zorder=3,
                 label=f"Latest-Frame ($Q=1$; {lifo['frames_delivered']} deliv., {lifo['frames_dropped_stale']} drop)")

    for rect in b1:
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 260, f"{h:,.0f}",
                 ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#991b1b", zorder=4)
    for rect in b2:
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 260, f"{h:,.0f}",
                 ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_TEAL, zorder=4)

    ax2.set_xticks(xb)
    ax2.set_xticklabels(metrics, fontsize=8.2)
    ax2.set_ylim(0, 16200)
    ax2.set_ylabel("Delivered Frame Age (ms)")
    ax2.set_title("(b) Genuine Kernel tc/netem Outages (48 s, 4 FPS)")
    ax2.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.94)

    fig.tight_layout(pad=1.2)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig_latency_breakdown.{ext}", bbox_inches="tight", pad_inches=0.20)
    plt.close(fig)
    print("[saved] fig_latency_breakdown.{pdf,png}")


def build_fig_fanout() -> None:
    den = json.loads((REPO / "pi5_results_from_pi" / "b4_pi5_energy_stock.json").read_text(encoding="utf-8"))
    den_p = json.loads((REPO / "pi5_results_from_pi" / "b4_pi5_energy_patch_stock.json").read_text(encoding="utf-8"))
    dsrv = json.loads((REPO / "pi5_results" / "b5_ubuntu_single.json").read_text(encoding="utf-8"))
    dmc = json.loads((REPO / "pi5_results" / "b5_ubuntu_multicam_fine.json").read_text(encoding="utf-8"))["rows"]

    def _srv(prof: str, mode: str, k: int) -> float:
        return float(next(r for r in dmc if r["profile"] == prof and r["mode"] == mode and int(r["K_cameras"]) == k)["dyn_j_per_frame"])

    srv_j24 = _srv("W4_Pcores", "full_jpeg", 24)
    srv_s24 = _srv("W4_Pcores", "sfp_6bpc_zstd", 24)
    srv_j26 = _srv("W4_Pcores", "full_jpeg", 26)
    srv_s48 = _srv("W4_Pcores", "sfp_6bpc_zstd", 48)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.95), gridspec_kw={"width_ratios": [1.24, 1.18]})

    dm = json.loads((REPO / "pi5_results" / "b3_matched.json").read_text(encoding="utf-8"))
    wire_m = {(r["dataset"], r["path"]): r["mean_KiB"] for r in dm["wire"]}

    names = [
        "Full-Edge\nJSON probe\n(0.14 KiB)",
        "JPEG Q75\n$W=1$\n(52.7 KiB)",
        f"Trained AE\n$W=1$\n({wire_m['coco', 'ae']:.1f} KiB)",
        f"SFP-6bPC\n$W=1$\n({wire_m['coco', 's6']:.1f} KiB)",
        "JPEG Q75\n$W4, K=24$\n(matched)",
        "SFP-6bPC\n$W4, K=24$\n(matched)",
        "JPEG Q75\n$W4, K=26$\n(top pass)",
        "SFP-6bPC\n$W4, K=48$\n($1.85\\times$)",
    ]
    edge_j = [
        den["full_yolov8n"]["mean_dyn_j"],
        den["jpeg_q75"]["mean_dyn_j"],
        den_p["learned_ae_d1_trained"]["mean_dyn_j"],
        den["sfp_6bpc_zstd"]["mean_dyn_j"],
        den["jpeg_q75"]["mean_dyn_j"],
        den["sfp_6bpc_zstd"]["mean_dyn_j"],
        den["jpeg_q75"]["mean_dyn_j"],
        den["sfp_6bpc_zstd"]["mean_dyn_j"],
    ]
    srv_j = [
        0.00,
        dsrv["yolov8n_full_jpeg_plus_nms"]["mean_dyn_j_per_frame"],
        dsrv["yolov8n_learned_ae_d1_server"]["mean_dyn_j_per_frame"],
        dsrv["yolov8n_sfp_6bpc_zstd"]["mean_dyn_j_per_frame"],
        srv_j24,
        srv_s24,
        srv_j26,
        srv_s48,
    ]
    x = np.arange(len(names))
    w = 0.58
    ax1.set_axisbelow(True)
    ax1.grid(True, axis="y", ls="--", alpha=0.25, zorder=0)
    ax1.grid(True, axis="x", ls="--", alpha=0.18, zorder=0)
    ax1.bar(x, edge_j, w, color=C_TEAL, zorder=3, label="Edge Pi 5 PMIC Dynamic (J/f)")
    ax1.bar(x, srv_j, w, bottom=edge_j, color=C_BLUE, alpha=0.92, zorder=3, label="Server Ubuntu RAPL Dynamic (J/f)")

    ax1.axvline(3.5, color="#334155", ls="--", lw=1.1, zorder=4)
    ax1.axvline(5.5, color="#334155", ls="--", lw=1.1, zorder=4)
    ax1.axvspan(3.5, 5.5, color="#fff7ed", alpha=0.55, zorder=0)
    ax1.axvspan(5.5, 7.72, color="#f0f9ff", alpha=0.65, zorder=0)
    ax1.text(1.50, 3.06, "Single-Stream ($W=1$)", ha="center", va="top", fontsize=7.7, fontweight="bold", color="#475569")
    ax1.text(4.50, 3.06, "Matched Load\n($W=4, K=24$)", ha="center", va="top", fontsize=7.3, fontweight="bold", color="#9a3412")
    ax1.text(6.60, 3.06, "Highest passes ($W=4$)\n$K=26$ vs. $48$", ha="center", va="top", fontsize=7.3, fontweight="bold", color=C_BLUE)

    for xi, (ej, sj) in enumerate(zip(edge_j, srv_j)):
        tot = ej + sj
        ax1.text(xi, tot + 0.045, f"{tot:.2f}", ha="center", va="bottom",
                 fontsize=7.6, fontweight="bold", color="#0f172a")
        if ej >= 0.25:
            ax1.text(xi, ej / 2.0, f"{ej:.2f}", ha="center", va="center",
                     fontsize=7.0, color="white", fontweight="bold")
        if sj >= 0.42:
            ax1.text(xi, ej + sj / 2.0, f"{sj:.2f}", ha="center", va="center",
                     fontsize=7.0, color="white", fontweight="bold")

    ax1.annotate("$-29.1\\%$ srv J\nbut $+11.8\\%$ comb.",
                 xy=(5.0, 1.60), xytext=(4.50, 2.34),
                 ha="center", va="center", fontsize=6.6, fontweight="bold", color="#9a3412",
                 bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_ORANGE, lw=0.85),
                 arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.05))

    ax1.annotate("$-46.6\\%$ srv J\n(0.61 vs. 1.14)\nNear-parity comb.\nat $1.85\\times$ cams",
                 xy=(7.0, 1.32), xytext=(6.60, 2.28),
                 ha="center", va="center", fontsize=6.5, fontweight="bold", color=C_BLUE,
                 bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_BLUE, lw=0.9),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1))

    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=6.8)
    ax1.set_xlim(-0.68, 7.68)
    ax1.set_ylim(0, 3.16)
    ax1.set_ylabel("Idle-Subtracted Dynamic Energy (J / frame)")
    ax1.set_title("(a) Dual-Side Compute Energy (Excl. Radio TX)")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.90), fontsize=6.7, frameon=True, facecolor="white", framealpha=0.95)

    # Panel (b): Clean Deployment Options Flowchart
    ax2.axis("off")
    ax2.set_xlim(0, 10.2)
    ax2.set_ylim(0, 10.0)
    ax2.set_title("(b) Deployment Options (CPU-Only IoT)", pad=8)

    BOX_PAD = 0.14

    def _box(cx, cy, bw, bh, text, fc, ec, tc="#0f172a", fs=7.7, bold=False):
        patch = FancyBboxPatch((cx - bw / 2, cy - bh / 2), bw, bh,
                               boxstyle=f"round,pad={BOX_PAD},rounding_size=0.22",
                               facecolor=fc, edgecolor=ec, linewidth=1.35, zorder=3)
        ax2.add_patch(patch)
        ax2.text(cx, cy, text, ha="center", va="center", fontsize=fs,
                 fontweight="bold" if bold else "normal", color=tc, linespacing=1.24, zorder=4)

    def _arrow(x0, y0, x1, y1, lbl="", lx=None, ly=None, ha="center", col="#334155"):
        arr = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>,head_length=5,head_width=3",
                              color=col, lw=1.3, shrinkA=0, shrinkB=0, zorder=2)
        ax2.add_patch(arr)
        if lbl:
            tx = (x0 + x1) / 2 if lx is None else lx
            ty = (y0 + y1) / 2 if ly is None else ly
            ax2.text(tx, ty, lbl, ha=ha, va="center", fontsize=7.3, fontweight="bold",
                     color=col, zorder=5)

    # Exact box centers and inner sizes (outer border = cy +/- (bh/2 + BOX_PAD))
    _box(4.85, 9.05, 7.6, 1.12,
         "Q1: Does edge node have ample power/thermal budget\n& is per-camera firmware updating acceptable?",
         "#f1f5f9", C_SLATE, fs=7.7, bold=True)
    _box(8.30, 6.60, 3.25, 1.60,
         "Full-Edge + JSON\n0.14 KiB probe | 0.87 J edge\nNo server inference\nonly detections transmitted",
         "#ecfdf5", "#059669", tc="#065f46", fs=6.8, bold=True)
    _box(3.10, 6.60, 5.20, 1.32,
         "Q2: Are uplink capacity or camera energy\nthe main constraints?",
         "#f1f5f9", C_SLATE, fs=7.5, bold=True)
    _box(1.85, 3.72, 3.35, 1.66,
         "JPEG Q75 \u00b7 52.7 KiB mean\n0.004 J on Pi \u00b7 26/32 streams\nat W = 4/8 \u00b7 \u22121.21 pp AP50\n(Q85 / H.264: Table 32)",
         "#fffbeb", C_ORANGE, tc="#92400e", fs=6.7, bold=True)
    _box(6.75, 3.72, 5.20, 1.64,
         "Q3: Does the payload fit the applicable budget?\nScreen dense INT8 first (Eq. (25) or \u00a76.2).\nCheck compressed sizes for borderline cases.",
         "#f1f5f9", C_SLATE, fs=7.0, bold=True)
    _box(3.15, 0.98, 5.65, 1.64,
         "Consider 6-bit SFP (SFP-6bPC-zstd)\nW4 highest tested passes: 48 vs. 26 (1.85\u00d7)\n\u221240 to \u221251% edge J/f | \u221246.6% W4 server J/f\n|\u0394AP50| \u2264 0.04 pp (5 models) | 0 B added codec weights",
         "#eff6ff", C_BLUE, tc="#1e3a8a", fs=6.5, bold=True)
    _box(8.30, 0.98, 3.25, 1.60,
         "Learned Codec\n(SC2 / Ladon) or\nswap backbone\n(Large ResNet-50 payloads)",
         "#fef2f2", C_RED, tc="#991b1b", fs=6.8, bold=True)

    # Exact outer borders:
    # Q1 bot = 9.05 - 0.56 - 0.14 = 8.35
    # Full-Edge top = 6.60 + 0.80 + 0.14 = 7.54; Q2 top = 6.60 + 0.66 + 0.14 = 7.40; Q2 bot = 5.80
    # JPEG top = 3.72 + 0.83 + 0.14 = 4.69; Q3 top = 3.72 + 0.82 + 0.14 = 4.68; Q3 bot = 2.76
    # SFP top = 0.98 + 0.82 + 0.14 = 1.94; Learned top = 0.98 + 0.80 + 0.14 = 1.92
    _arrow(6.95, 8.35, 8.15, 7.54, "YES", lx=7.85, ly=8.04, ha="left", col="#059669")
    _arrow(3.40, 8.35, 3.10, 7.40, "NO (offload)", lx=3.02, ly=7.92, ha="right", col=C_SLATE)
    _arrow(2.05, 5.80, 1.85, 4.69, "YES", lx=1.72, ly=5.26, ha="right", col=C_ORANGE)
    _arrow(4.60, 5.80, 6.05, 4.68, "NO (fleet/AP50)", lx=5.55, ly=5.38, ha="left", col=C_BLUE)
    _arrow(5.05, 2.76, 3.85, 1.94, "Fits", lx=4.22, ly=2.42, ha="right", col=C_BLUE)
    _arrow(7.90, 2.76, 8.20, 1.92, "Over budget", lx=8.28, ly=2.36, ha="left", col=C_RED)

    fig.tight_layout(pad=1.0)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig_fanout.{ext}", bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    print("[saved] fig_fanout.{pdf,png}")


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
    build_fig_fanout()
    build_fig_paired_bootstrap()
