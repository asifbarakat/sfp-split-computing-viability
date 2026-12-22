#!/usr/bin/env python3
"""
b2_reconciliations.py — B2 Numerical Reconciliations & Leak-Free Calibration (R4.4, R4.5)
==========================================================================================
Built 100% on eval_core.py (Rule-3 range-expanded nudged quant, ZERO oracle zero_mask,
Rule-4 SFP2 binary wire protocol with exact header bytes, unified metric suite):

  Part A: Leak-free tau-threshold sweep on 500 seeded COCO train2017 images (seed=42,
          0% overlap with val2017) -> tab:sweep + paper/figures/fig_sweep.pdf/.png.
  Part B: True n=50 COCO val2017 quantization resilience (fixing Round-1 n=1 bus.jpg)
          across YOLOv8n, YOLOv5nu, YOLO11n, YOLO26n, EfficientDet-D0, MobileNetV3-FPN -> tab:int8.
  Part C: Reconciled Layer Ablation (n=100 COCO val2017, uniform tau=0.05 + nudged INT8) -> tab:ablation.
  Part D: Real COCO-trained activation-magnitude distributions (YOLOv8n, YOLO11n, EfficientDet-D0,
          Faster R-CNN-MobileNetV3-FPN, RetinaNet-R50-FPN) -> paper/figures/fig_activation_dist.pdf/.png.
  Part E: Entropy-coding & low-bit operational frontier (n=500 COCO val2017, true FP32 baseline,
          exact SFP2 wire KiB including header+meta) -> tab:entropy + operational half of tab:quant.

Output: pi5_results/b2_reconciliations.json + regenerated figures.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.models.detection as tv_det
from ultralytics import YOLO

import eval_core as ec

REPO = Path(__file__).resolve().parent
COCO_VAL_DIR = REPO / "datasets" / "coco" / "images" / "val2017"
COCO_TR500_DIR = REPO / "datasets" / "coco" / "images" / "train2017_subset_500_seed42"
OUT_JSON = REPO / "pi5_results" / "b2_reconciliations.json"
FIG_DIR = REPO / "paper" / "figures"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _load_images(folder: Path, limit: int | None = None, seed: int = 42) -> list[Path]:
    paths = sorted(folder.glob("*.jpg"))
    if not paths:
        raise FileNotFoundError(f"No .jpg images found in {folder}")
    if limit is not None and limit < len(paths):
        paths = sorted(random.Random(seed).sample(paths, limit))
    return paths


# --------------------------------------------------------------------------- #
# Part A: Leak-Free tau-Threshold Sweep on 500 Seeded COCO train2017 Images
# --------------------------------------------------------------------------- #
def run_part_a_tau_sweep(net: torch.nn.Module, split_info: dict[str, Any]) -> dict[str, Any]:
    print("\n[Part A] Leak-free tau-threshold sweep on 500 seeded COCO train2017 images (seed=42)...")
    imgs = _load_images(COCO_TR500_DIR, limit=500, seed=42)
    taus = [0.00, 0.01, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.30, 0.50]

    per_tau_metrics: dict[float, list[dict[str, Any]]] = {t: [] for t in taus}
    per_tau_spars: dict[float, list[float]] = {t: [] for t in taus}
    per_tau_layer_spars: dict[float, dict[int, list[float]]] = {
        t: {lid: [] for lid in split_info["split_layers"]} for t in taus
    }
    per_tau_confs: dict[float, list[float]] = {t: [] for t in taus}
    per_tau_dets: dict[float, list[int]] = {t: [] for t in taus}

    t0 = time.perf_counter()
    for idx, p in enumerate(imgs):
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        lb, meta = ec.letterbox_image(bgr, new_shape=640, stride=32, auto=True)
        x = ec.bgr_to_model_tensor(lb, device=DEVICE)

        # Extract backbone features ONCE per image, compute true FP32 baseline
        bb = ec.run_ultralytics_backbone(net, x, split_info)
        orig_hw = (meta["orig_h"], meta["orig_w"])
        lb_hw = (meta["lb_h"], meta["lb_w"])
        pad_hw = (meta["pad_h"], meta["pad_w"])
        base_dets = ec.run_ultralytics_neckhead(
            net, bb, split_info, conf=0.25, iou=0.7, orig_shape=orig_hw, lb_shape=lb_hw, pad_hw=pad_hw
        )

        for tau in taus:
            comp_deq = {}
            tot_e, zero_e = 0, 0
            for lid, feat in bb.items():
                c = ec.compress_sfp_tensor(feat, tau=tau, bits=8, per_channel=False)
                comp_deq[lid] = c["deq"]
                n_el = feat.numel()
                tot_e += n_el
                zero_e += int(round(c["sparsity_frac"] * n_el))
                per_tau_layer_spars[tau][lid].append(c["sparsity_frac"])

            pipe_dets = ec.run_ultralytics_neckhead(
                net, comp_deq, split_info, conf=0.25, iou=0.7, orig_shape=orig_hw, lb_shape=lb_hw, pad_hw=pad_hw
            )
            m = ec.compute_detection_metrics(base_dets, pipe_dets, iou_thr=0.5, mode="hungarian")
            per_tau_metrics[tau].append(m)
            per_tau_spars[tau].append(zero_e / float(tot_e))
            per_tau_dets[tau].append(len(pipe_dets[0]))
            if len(pipe_dets[1]) > 0:
                per_tau_confs[tau].append(float(np.mean(pipe_dets[1])))

        if (idx + 1) % 100 == 0:
            print(f"  tau-sweep progress: {idx + 1}/{len(imgs)} ({time.perf_counter() - t0:.1f}s)")

    summary = []
    for tau in taus:
        agg = ec.aggregate_detection_metrics(per_tau_metrics[tau])
        f1 = agg["micro_f1"] * 100.0
        status = "Safe (deployed)" if abs(tau - 0.05) < 1e-9 else (
            "Safe" if tau <= 0.07 + 1e-9 else ("Marginal" if tau <= 0.20 + 1e-9 else "Failure")
        )
        row = {
            "tau": tau,
            "avg_sparsity_pct": round(float(np.mean(per_tau_spars[tau])) * 100.0, 2),
            "layer_sparsity_pct": {
                str(lid): round(float(np.mean(per_tau_layer_spars[tau][lid])) * 100.0, 2)
                for lid in split_info["split_layers"]
            },
            "mean_dets": round(float(np.mean(per_tau_dets[tau])), 2),
            "std_dets": round(float(np.std(per_tau_dets[tau], ddof=1)), 2),
            "mean_conf": round(float(np.mean(per_tau_confs[tau])) if per_tau_confs[tau] else 0.0, 3),
            "micro_precision_pct": round(agg["micro_precision"] * 100.0, 2),
            "micro_recall_pct": round(agg["micro_recall"] * 100.0, 2),
            "micro_f1_pct": round(f1, 2),
            "fidelity_pct": round(agg["fidelity"]["mean"] * 100.0, 2),
            "fidelity_sym_pct": round(agg["fidelity_sym"]["mean"] * 100.0, 2),
            "status": status,
        }
        summary.append(row)
        print(
            f"  tau={tau:4.2f} | sprs={row['avg_sparsity_pct']:5.1f}% | "
            f"F1={row['micro_f1_pct']:5.2f}% | F_sym={row['fidelity_sym_pct']:5.2f}% | {status}"
        )

    # Plot publication fig_sweep.pdf (+ .png)
    _plot_sweep_figure(summary)
    return {"dataset": "COCO train2017 subset (n=500, seed=42, 0% val2017 overlap)", "n_images": len(imgs), "rows": summary}


def _plot_sweep_figure(rows: list[dict[str, Any]]) -> None:
    taus = [r["tau"] for r in rows]
    f1s = [r["micro_f1_pct"] for r in rows]
    fsyms = [r["fidelity_sym_pct"] for r in rows]
    sprs = [r["avg_sparsity_pct"] for r in rows]

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9})
    fig, ax1 = plt.subplots(figsize=(7.6, 3.9), dpi=220)

    ax1.axvspan(0.0, 0.085, color="#d1fae5", alpha=0.55, label="Safe zone ($\\tau \\leq 0.07$)")
    ax1.axvspan(0.085, 0.25, color="#fef3c7", alpha=0.55, label="Marginal zone ($0.10 \\leq \\tau \\leq 0.20$)")
    ax1.axvspan(0.25, 0.52, color="#fee2e2", alpha=0.50, label="Collapse zone ($\\tau \\geq 0.30$)")

    l1 = ax1.plot(taus, f1s, "o-", color="#1f7a8c", lw=2.0, ms=5.5, label="Micro $F_1$ (%)")
    l2 = ax1.plot(taus, fsyms, "s--", color="#0f4c5c", lw=1.6, ms=4.8, label="Symmetric Fidelity $\\mathcal{F}_{\\mathrm{sym}}$ (%)")
    ax1.axvline(0.05, color="#15803d", lw=1.4, ls=":")
    ax1.annotate(
        "Deployed $\\tau = 0.05$\n(calibrated on train2017)",
        xy=(0.05, f1s[3]), xytext=(0.075, 58),
        fontsize=8.0, fontweight="bold", color="#15803d",
        arrowprops=dict(arrowstyle="->", color="#15803d", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#15803d", alpha=0.95),
    )
    ax1.set_xlabel("Magnitude Sparsity Threshold $\\tau$ (native activation scale)")
    ax1.set_ylabel("Detection Preservation (%)", color="#1f7a8c")
    ax1.set_xlim(-0.01, 0.515)
    ax1.set_ylim(0, 105)
    ax1.grid(True, ls=":", alpha=0.4)

    ax2 = ax1.twinx()
    l3 = ax2.plot(taus, sprs, "^:", color="#c0392b", lw=1.6, ms=5.0, label="Mean Sparsity (%)")
    ax2.set_ylabel("Pruned Activations (%)", color="#c0392b")
    ax2.set_ylim(0, 105)

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(
        handles1 + handles2, labels1 + labels2,
        loc="upper center", bbox_to_anchor=(0.5, -0.17),
        fontsize=7.7, framealpha=0.95, ncol=3,
    )
    ax1.set_title("Leak-Free Sparsity Threshold Calibration on COCO train2017 ($n = 500$, seed 42)", fontweight="bold")

    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig_sweep.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [saved] {FIG_DIR / 'fig_sweep.pdf'} (+ .png)")


# --------------------------------------------------------------------------- #
# Part B: True n=50 COCO val2017 Quantization Resilience (tab:int8)
# --------------------------------------------------------------------------- #
def run_part_b_int8_resilience() -> dict[str, Any]:
    print("\n[Part B] True n=50 COCO val2017 quantization resilience (tab:int8, Rule-3 zero-oracle)...")
    imgs = _load_images(COCO_VAL_DIR, limit=50, seed=42)
    results = []

    # 1. Ultralytics YOLO models
    yolo_specs = [
        ("YOLOv8n", "yolov8n.pt", None),
        ("YOLOv5nu [4,6,10]", "yolov5nu.pt", None),
        ("YOLO11n", "yolo11n.pt", None),
        ("YOLO26n", "yolo26n.pt", None),
    ]
    for name, weights, sp in yolo_specs:
        y_model = YOLO(str(REPO / weights))
        net = y_model.model.to(DEVICE).eval()
        info = ec.discover_ultralytics_split(net, split_after=sp)
        m_int8, m_6b, kb_int8, kb_6b = [], [], [], []
        for p in imgs:
            bgr = cv2.imread(str(p))
            lb, meta = ec.letterbox_image(bgr, new_shape=640, stride=32, auto=True)
            x = ec.bgr_to_model_tensor(lb, device=DEVICE)
            bb = ec.run_ultralytics_backbone(net, x, info)
            ohw, lhw, phw = (meta["orig_h"], meta["orig_w"]), (meta["lb_h"], meta["lb_w"]), (meta["pad_h"], meta["pad_w"])
            base = ec.run_ultralytics_neckhead(net, bb, info, conf=0.25, iou=0.7, orig_shape=ohw, lb_shape=lhw, pad_hw=phw)

            c8 = {lid: ec.compress_sfp_tensor(t, tau=0.05, bits=8, per_channel=False) for lid, t in bb.items()}
            _, bd8 = ec.serialize_sfp_packet(c8, meta["orig_h"], meta["orig_w"], meta["pad_h"], meta["pad_w"], bits=8, per_channel=False, codec="none")
            d8 = ec.run_ultralytics_neckhead(net, {l: c8[l]["deq"] for l in c8}, info, conf=0.25, iou=0.7, orig_shape=ohw, lb_shape=lhw, pad_hw=phw)
            m_int8.append(ec.compute_detection_metrics(base, d8, mode="hungarian"))
            kb_int8.append(bd8["total_bytes"] / 1024.0)

            c6 = {lid: ec.compress_sfp_tensor(t, tau=0.05, bits=6, per_channel=True) for lid, t in bb.items()}
            _, bd6 = ec.serialize_sfp_packet(c6, meta["orig_h"], meta["orig_w"], meta["pad_h"], meta["pad_w"], bits=6, per_channel=True, codec="zstd", zstd_level=3)
            d6 = ec.run_ultralytics_neckhead(net, {l: c6[l]["deq"] for l in c6}, info, conf=0.25, iou=0.7, orig_shape=ohw, lb_shape=lhw, pad_hw=phw)
            m_6b.append(ec.compute_detection_metrics(base, d6, mode="hungarian"))
            kb_6b.append(bd6["total_bytes"] / 1024.0)

        a8 = ec.aggregate_detection_metrics(m_int8)
        a6 = ec.aggregate_detection_metrics(m_6b)
        row = {
            "model": name,
            "n_images": len(imgs),
            "dense_int8": {
                "mean_wire_kib": round(float(np.mean(kb_int8)), 1),
                "micro_f1_pct": round(a8["micro_f1"] * 100.0, 2),
                "fidelity_pct": round(a8["fidelity"]["mean"] * 100.0, 2),
                "fidelity_sym_pct": round(a8["fidelity_sym"]["mean"] * 100.0, 2),
                "mean_conf_delta": round(a8["mean_conf_delta"]["mean"], 4),
            },
            "sfp_6bpc_zstd": {
                "mean_wire_kib": round(float(np.mean(kb_6b)), 1),
                "micro_f1_pct": round(a6["micro_f1"] * 100.0, 2),
                "fidelity_pct": round(a6["fidelity"]["mean"] * 100.0, 2),
                "fidelity_sym_pct": round(a6["fidelity_sym"]["mean"] * 100.0, 2),
                "mean_conf_delta": round(a6["mean_conf_delta"]["mean"], 4),
            },
        }
        results.append(row)
        print(
            f"  {name:<24s} | INT8: {row['dense_int8']['mean_wire_kib']:5.1f} KiB, F1={row['dense_int8']['micro_f1_pct']:5.2f}%, "
            f"dConf={row['dense_int8']['mean_conf_delta']:.4f} | "
            f"6b-zstd: {row['sfp_6bpc_zstd']['mean_wire_kib']:5.1f} KiB, F1={row['sfp_6bpc_zstd']['micro_f1_pct']:5.2f}%"
        )

    # 2. EfficientDet-D0 (native 512)
    from effdet import create_model
    ed_bench = create_model("tf_efficientdet_d0", bench_task="predict", pretrained=True, image_size=(512, 512)).to(DEVICE).eval()
    mean_t = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
    m_int8, m_6b, kb_int8, kb_6b = [], [], [], []
    cap_ed: dict[int, torch.Tensor] = {}
    st_ed = {"inject": False, "deq": {}}

    def ed_hook(mod, inp, out):
        if not st_ed["inject"]:
            cap_ed.clear()
            for i, t in enumerate(out):
                cap_ed[i] = t.detach().clone()
            return out
        return [st_ed["deq"][i] for i in range(len(out))]

    h_ed = ed_bench.model.backbone.register_forward_hook(ed_hook)
    try:
        for p in imgs:
            bgr = cv2.imread(str(p))
            lb, meta = ec.letterbox_image(bgr, new_shape=512, stride=128, auto=False)
            x = (ec.bgr_to_model_tensor(lb, device=DEVICE) - mean_t) / std_t
            st_ed["inject"] = False
            with torch.no_grad():
                ob = ed_bench(x)[0].cpu().numpy()
            kb_b = ob[ob[:, 4] >= 0.25]
            base = (kb_b[:, :4].astype(np.float32), kb_b[:, 4].astype(np.float32), kb_b[:, 5].astype(np.int64))

            c8 = {i: ec.compress_sfp_tensor(t, tau=0.05, bits=8, per_channel=False) for i, t in cap_ed.items()}
            _, bd8 = ec.serialize_sfp_packet(c8, meta["orig_h"], meta["orig_w"], meta["pad_h"], meta["pad_w"], bits=8, per_channel=False, codec="none")
            st_ed["deq"] = {i: c8[i]["deq"] for i in c8}; st_ed["inject"] = True
            with torch.no_grad():
                o8 = ed_bench(x)[0].cpu().numpy()
            k8 = o8[o8[:, 4] >= 0.25]
            m_int8.append(ec.compute_detection_metrics(base, (k8[:, :4], k8[:, 4], k8[:, 5].astype(np.int64)), mode="hungarian"))
            kb_int8.append(bd8["total_bytes"] / 1024.0)

            c6 = {i: ec.compress_sfp_tensor(t, tau=0.05, bits=6, per_channel=True) for i, t in cap_ed.items()}
            _, bd6 = ec.serialize_sfp_packet(c6, meta["orig_h"], meta["orig_w"], meta["pad_h"], meta["pad_w"], bits=6, per_channel=True, codec="zstd", zstd_level=3)
            st_ed["deq"] = {i: c6[i]["deq"] for i in c6}; st_ed["inject"] = True
            with torch.no_grad():
                o6 = ed_bench(x)[0].cpu().numpy()
            k6 = o6[o6[:, 4] >= 0.25]
            m_6b.append(ec.compute_detection_metrics(base, (k6[:, :4], k6[:, 4], k6[:, 5].astype(np.int64)), mode="hungarian"))
            kb_6b.append(bd6["total_bytes"] / 1024.0)
    finally:
        h_ed.remove()

    a8, a6 = ec.aggregate_detection_metrics(m_int8), ec.aggregate_detection_metrics(m_6b)
    row_ed = {
        "model": "EfficientDet-D0 (512)",
        "n_images": len(imgs),
        "dense_int8": {
            "mean_wire_kib": round(float(np.mean(kb_int8)), 1),
            "micro_f1_pct": round(a8["micro_f1"] * 100.0, 2),
            "fidelity_pct": round(a8["fidelity"]["mean"] * 100.0, 2),
            "fidelity_sym_pct": round(a8["fidelity_sym"]["mean"] * 100.0, 2),
            "mean_conf_delta": round(a8["mean_conf_delta"]["mean"], 4),
        },
        "sfp_6bpc_zstd": {
            "mean_wire_kib": round(float(np.mean(kb_6b)), 1),
            "micro_f1_pct": round(a6["micro_f1"] * 100.0, 2),
            "fidelity_pct": round(a6["fidelity"]["mean"] * 100.0, 2),
            "fidelity_sym_pct": round(a6["fidelity_sym"]["mean"] * 100.0, 2),
            "mean_conf_delta": round(a6["mean_conf_delta"]["mean"], 4),
        },
    }
    results.append(row_ed)
    print(
        f"  {'EfficientDet-D0 (512)':<24s} | INT8: {row_ed['dense_int8']['mean_wire_kib']:5.1f} KiB, F1={row_ed['dense_int8']['micro_f1_pct']:5.2f}%, "
        f"dConf={row_ed['dense_int8']['mean_conf_delta']:.4f} | "
        f"6b-zstd: {row_ed['sfp_6bpc_zstd']['mean_wire_kib']:5.1f} KiB, F1={row_ed['sfp_6bpc_zstd']['micro_f1_pct']:5.2f}%"
    )

    # 3. Faster R-CNN-MobileNetV3-Large-FPN (native 800)
    tv_m = tv_det.fasterrcnn_mobilenet_v3_large_fpn(weights="DEFAULT").to(DEVICE).eval()
    m_int8, m_6b, kb_int8, kb_6b = [], [], [], []
    cap_tv: dict[int, torch.Tensor] = {}
    keys_tv: list[str] = []
    st_tv = {"inject": False, "deq": {}}

    def tv_hook(mod, inp, out):
        if not st_tv["inject"]:
            cap_tv.clear(); keys_tv.clear()
            for i, (k, v) in enumerate(out.items()):
                keys_tv.append(str(k)); cap_tv[i] = v.detach().clone()
            return out
        new_o = type(out)()
        for i, k in enumerate(keys_tv):
            new_o[k] = st_tv["deq"][i]
        return new_o

    h_tv = tv_m.backbone.body.register_forward_hook(tv_hook)
    try:
        for p in imgs:
            bgr = cv2.imread(str(p))
            rgb = bgr[..., ::-1].copy()
            x = torch.from_numpy(rgb.transpose(2, 0, 1)).to(DEVICE, dtype=torch.float32).div_(255.0)
            st_tv["inject"] = False
            with torch.no_grad():
                ob = tv_m([x])[0]
            kb = ob["scores"] >= 0.25
            base = (ob["boxes"][kb].cpu().numpy(), ob["scores"][kb].cpu().numpy(), ob["labels"][kb].cpu().numpy())

            c8 = {i: ec.compress_sfp_tensor(t, tau=0.05, bits=8, per_channel=False) for i, t in cap_tv.items()}
            _, bd8 = ec.serialize_sfp_packet(c8, bgr.shape[0], bgr.shape[1], 0, 0, bits=8, per_channel=False, codec="none")
            st_tv["deq"] = {i: c8[i]["deq"] for i in c8}; st_tv["inject"] = True
            with torch.no_grad():
                o8 = tv_m([x])[0]
            k8 = o8["scores"] >= 0.25
            m_int8.append(ec.compute_detection_metrics(base, (o8["boxes"][k8].cpu().numpy(), o8["scores"][k8].cpu().numpy(), o8["labels"][k8].cpu().numpy()), mode="hungarian"))
            kb_int8.append(bd8["total_bytes"] / 1024.0)

            c6 = {i: ec.compress_sfp_tensor(t, tau=0.05, bits=6, per_channel=True) for i, t in cap_tv.items()}
            _, bd6 = ec.serialize_sfp_packet(c6, bgr.shape[0], bgr.shape[1], 0, 0, bits=6, per_channel=True, codec="zstd", zstd_level=3)
            st_tv["deq"] = {i: c6[i]["deq"] for i in c6}; st_tv["inject"] = True
            with torch.no_grad():
                o6 = tv_m([x])[0]
            k6 = o6["scores"] >= 0.25
            m_6b.append(ec.compute_detection_metrics(base, (o6["boxes"][k6].cpu().numpy(), o6["scores"][k6].cpu().numpy(), o6["labels"][k6].cpu().numpy()), mode="hungarian"))
            kb_6b.append(bd6["total_bytes"] / 1024.0)
    finally:
        h_tv.remove()

    a8, a6 = ec.aggregate_detection_metrics(m_int8), ec.aggregate_detection_metrics(m_6b)
    row_tv = {
        "model": "Faster R-CNN-MNv3 (nat.800)",
        "n_images": len(imgs),
        "dense_int8": {
            "mean_wire_kib": round(float(np.mean(kb_int8)), 1),
            "micro_f1_pct": round(a8["micro_f1"] * 100.0, 2),
            "fidelity_pct": round(a8["fidelity"]["mean"] * 100.0, 2),
            "fidelity_sym_pct": round(a8["fidelity_sym"]["mean"] * 100.0, 2),
            "mean_conf_delta": round(a8["mean_conf_delta"]["mean"], 4),
        },
        "sfp_6bpc_zstd": {
            "mean_wire_kib": round(float(np.mean(kb_6b)), 1),
            "micro_f1_pct": round(a6["micro_f1"] * 100.0, 2),
            "fidelity_pct": round(a6["fidelity"]["mean"] * 100.0, 2),
            "fidelity_sym_pct": round(a6["fidelity_sym"]["mean"] * 100.0, 2),
            "mean_conf_delta": round(a6["mean_conf_delta"]["mean"], 4),
        },
    }
    results.append(row_tv)
    print(
        f"  {'Faster R-CNN-MNv3 (800)':<24s} | INT8: {row_tv['dense_int8']['mean_wire_kib']:5.1f} KiB, F1={row_tv['dense_int8']['micro_f1_pct']:5.2f}%, "
        f"dConf={row_tv['dense_int8']['mean_conf_delta']:.4f} | "
        f"6b-zstd: {row_tv['sfp_6bpc_zstd']['mean_wire_kib']:5.1f} KiB, F1={row_tv['sfp_6bpc_zstd']['micro_f1_pct']:5.2f}%"
    )
    del ed_bench, tv_m
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    return {"dataset": "COCO val2017 (n=50, seed=42)", "models": results}


# --------------------------------------------------------------------------- #
# Part C: Reconciled Layer Ablation (n=100 COCO val2017, uniform tau=0.05 + INT8)
# --------------------------------------------------------------------------- #
def run_part_c_ablation(net: torch.nn.Module, split_info: dict[str, Any]) -> dict[str, Any]:
    print("\n[Part C] Reconciled layer ablation on n=100 COCO val2017 (uniform tau=0.05 + nudged INT8)...")
    imgs = _load_images(COCO_VAL_DIR, limit=100, seed=42)
    scenarios = [
        ("All Layers (4, 6, 9)", None),
        ("Without Layer 4", 4),
        ("Without Layer 6", 6),
        ("Without Layer 9", 9),
    ]
    rows_by_sc: dict[str, list[dict[str, Any]]] = {name: [] for name, _ in scenarios}
    any_det_by_sc: dict[str, list[int]] = {name: [] for name, _ in scenarios}
    dets_by_sc: dict[str, list[int]] = {name: [] for name, _ in scenarios}

    for p in imgs:
        bgr = cv2.imread(str(p))
        lb, meta = ec.letterbox_image(bgr, new_shape=640, stride=32, auto=True)
        x = ec.bgr_to_model_tensor(lb, device=DEVICE)
        bb = ec.run_ultralytics_backbone(net, x, split_info)
        ohw, lhw, phw = (meta["orig_h"], meta["orig_w"]), (meta["lb_h"], meta["lb_w"]), (meta["pad_h"], meta["pad_w"])
        base = ec.run_ultralytics_neckhead(net, bb, split_info, conf=0.25, iou=0.7, orig_shape=ohw, lb_shape=lhw, pad_hw=phw)
        comp = {lid: ec.compress_sfp_tensor(t, tau=0.05, bits=8, per_channel=False)["deq"] for lid, t in bb.items()}

        for name, drop_lid in scenarios:
            inp_map = {lid: (torch.zeros_like(t) if lid == drop_lid else t) for lid, t in comp.items()}
            out = ec.run_ultralytics_neckhead(net, inp_map, split_info, conf=0.25, iou=0.7, orig_shape=ohw, lb_shape=lhw, pad_hw=phw)
            rows_by_sc[name].append(ec.compute_detection_metrics(base, out, mode="hungarian"))
            any_det_by_sc[name].append(1 if len(out[0]) > 0 else 0)
            dets_by_sc[name].append(len(out[0]))

    summary = []
    for name, drop_lid in scenarios:
        agg = ec.aggregate_detection_metrics(rows_by_sc[name])
        f1 = agg["micro_f1"] * 100.0
        status = "Baseline" if drop_lid is None else ("Critical" if f1 < 15.0 else "Partial")
        r = {
            "scenario": name,
            "mean_dets": round(float(np.mean(dets_by_sc[name])), 2),
            "micro_precision_pct": round(agg["micro_precision"] * 100.0, 2),
            "micro_recall_pct": round(agg["micro_recall"] * 100.0, 2),
            "micro_f1_pct": round(f1, 2),
            "fidelity_sym_pct": round(agg["fidelity_sym"]["mean"] * 100.0, 2),
            "fidelity_sym_sd": round(agg["fidelity_sym"]["sd"] * 100.0, 2),
            "any_dets_pct": round(float(np.mean(any_det_by_sc[name])) * 100.0, 1),
            "status": status,
        }
        summary.append(r)
        print(f"  {name:<22s} | dets={r['mean_dets']:4.2f} | F1={r['micro_f1_pct']:5.2f}% | F_sym={r['fidelity_sym_pct']:5.1f}% | any={r['any_dets_pct']:5.1f}%")
    return {"dataset": "COCO val2017 (n=100, seed=42, uniform tau=0.05 + nudged INT8)", "scenarios": summary}


# --------------------------------------------------------------------------- #
# Part D: Real COCO-Trained Activation Distributions (fig_activation_dist v2)
# --------------------------------------------------------------------------- #
def run_part_d_activation_dists() -> dict[str, Any]:
    print("\n[Part D] Collecting real COCO-trained activation-magnitude distributions (n=60 val2017)...")
    imgs = _load_images(COCO_VAL_DIR, limit=60, seed=42)
    rng = np.random.default_rng(42)
    samples_per_img = 6000  # 360k activation samples per detector

    det_stats: dict[str, dict[str, Any]] = {}
    det_samples: dict[str, np.ndarray] = {}

    def _subsample(tensors: list[torch.Tensor]) -> np.ndarray:
        flat = np.concatenate([t.detach().abs().reshape(-1).cpu().numpy() for t in tensors])
        if flat.size > samples_per_img:
            idx = rng.choice(flat.size, size=samples_per_img, replace=False)
            return flat[idx]
        return flat

    # 1. YOLOv8n & YOLO11n
    for label, w in [("YOLOv8n (SiLU)", "yolov8n.pt"), ("YOLO11n (SiLU)", "yolo11n.pt")]:
        net = YOLO(str(REPO / w)).model.to(DEVICE).eval()
        info = ec.discover_ultralytics_split(net)
        chunks = []
        for p in imgs:
            bgr = cv2.imread(str(p))
            lb, _ = ec.letterbox_image(bgr, 640, stride=32, auto=True)
            bb = ec.run_ultralytics_backbone(net, ec.bgr_to_model_tensor(lb, device=DEVICE), info)
            chunks.append(_subsample(list(bb.values())))
        det_samples[label] = np.concatenate(chunks)
        del net

    # 2. EfficientDet-D0 (Swish/SiLU)
    from effdet import create_model
    ed = create_model("tf_efficientdet_d0", bench_task="predict", pretrained=True, image_size=(512, 512)).to(DEVICE).eval()
    mean_t = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
    chunks = []
    for p in imgs:
        bgr = cv2.imread(str(p))
        lb, _ = ec.letterbox_image(bgr, 512, stride=128, auto=False)
        x = (ec.bgr_to_model_tensor(lb, device=DEVICE) - mean_t) / std_t
        with torch.no_grad():
            feats = ed.model.backbone(x)
        chunks.append(_subsample(list(feats)))
    det_samples["EfficientDet-D0 (Swish)"] = np.concatenate(chunks)
    del ed

    # 3. Faster R-CNN-MobileNetV3-FPN (Hardswish/ReLU) & RetinaNet-R50-FPN (ReLU)
    for label, ctor in [
        ("MobileNetV3-FPN (Hardswish)", "fasterrcnn_mobilenet_v3_large_fpn"),
        ("RetinaNet-R50-FPN (ReLU)", "retinanet_resnet50_fpn"),
    ]:
        m = getattr(tv_det, ctor)(weights="DEFAULT").to(DEVICE).eval()
        chunks = []
        for p in imgs:
            bgr = cv2.imread(str(p))
            x = torch.from_numpy(bgr[..., ::-1].copy().transpose(2, 0, 1)).to(DEVICE, dtype=torch.float32).div_(255.0)
            with torch.no_grad():
                imgs_t, _ = m.transform([x], None)
                feats = m.backbone.body(imgs_t.tensors)
            chunks.append(_subsample(list(feats.values())))
        det_samples[label] = np.concatenate(chunks)
        del m

    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    for label, arr in det_samples.items():
        det_stats[label] = {
            "n_samples": int(arr.size),
            "exact_zero_pct": round(float(np.mean(arr == 0.0) * 100.0), 2),
            "below_tau005_pct": round(float(np.mean(arr < 0.05) * 100.0), 2),
            "p7_threshold": round(float(np.percentile(arr, 7.0)), 4),
            "median_abs": round(float(np.median(arr)), 4),
            "p95_abs": round(float(np.percentile(arr, 95.0)), 4),
        }
        print(
            f"  {label:<28s} | zero={det_stats[label]['exact_zero_pct']:5.1f}% | "
            f"<0.05={det_stats[label]['below_tau005_pct']:5.1f}% | med={det_stats[label]['median_abs']:.3f}"
        )

    # Plot mathematically clean 2-panel figure: (a) log10(|x|) density on positive values + (b) CCDF P(|x| >= tau)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9), dpi=220)
    palette = {
        "YOLOv8n (SiLU)": ("#1f7a8c", "-", 2.0),
        "YOLO11n (SiLU)": ("#2a9d8f", "--", 1.8),
        "EfficientDet-D0 (Swish)": ("#e76f51", "-.", 1.9),
        "MobileNetV3-FPN (Hardswish)": ("#7c3aed", "-", 1.8),
        "RetinaNet-R50-FPN (ReLU)": ("#c0392b", ":", 2.1),
    }

    log_bins = np.linspace(-3.0, 1.3, 90)
    log_centers = 0.5 * (log_bins[:-1] + log_bins[1:])
    tau_grid = np.logspace(-3.0, 0.7, 140)

    for label, arr in det_samples.items():
        col, ls, lw = palette[label]
        # Panel (a): True probability density in log10(|x|) space over non-zero activations
        pos = arr[arr > 1e-4]
        hist, _ = np.histogram(np.log10(pos), bins=log_bins, density=True)
        ax1.plot(10 ** log_centers, hist, color=col, ls=ls, lw=lw, label=label)

        # Panel (b): Exact complementary CDF P(|x| >= tau) including exact ReLU zeros
        ccdf = np.array([np.mean(arr >= t) * 100.0 for t in tau_grid])
        ax2.plot(tau_grid, ccdf, color=col, ls=ls, lw=lw, label=label)

    ax1.axvline(0.05, color="#111111", lw=1.2, ls="--")
    ax1.text(0.056, ax1.get_ylim()[1] * 0.88, "$\\tau = 0.05$", fontsize=8.2, fontweight="bold")
    ax1.set_xscale("log")
    ax1.set_xlabel("Non-Zero Activation Magnitude $|x|$ (log scale)")
    ax1.set_ylabel("Density $p(\\log_{10}|x|)$")
    ax1.set_title("(a) Non-Zero Log-Magnitude Density (Real COCO Detectors)", fontweight="bold")
    ax1.grid(True, which="major", ls=":", alpha=0.4)

    ax2.axvline(0.05, color="#111111", lw=1.2, ls="--")
    ax2.text(0.056, 10, "$\\tau = 0.05$", fontsize=8.2, fontweight="bold")
    ax2.set_xscale("log")
    ax2.set_xlabel("Magnitude Threshold $\\tau$ (log scale)")
    ax2.set_ylabel("Retained Activations $P(|x| \\geq \\tau)$ (%)")
    ax2.set_ylim(0, 104)
    ax2.set_title("(b) Survival Curve Including Exact ReLU Zeros", fontweight="bold")
    ax2.grid(True, which="major", ls=":", alpha=0.4)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=5, fontsize=7.8, framealpha=0.95)

    fig.tight_layout(w_pad=1.6)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig_activation_dist.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [saved] {FIG_DIR / 'fig_activation_dist.pdf'} (+ .png)")
    return {"dataset": "COCO val2017 (n=60, 360k samples/detector)", "detectors": det_stats}


# --------------------------------------------------------------------------- #
# Part E: Operational Wire & Low-Bit Frontier (n=500 COCO val2017, true FP32 base)
# --------------------------------------------------------------------------- #
def run_part_e_wire_frontier(net: torch.nn.Module, split_info: dict[str, Any]) -> dict[str, Any]:
    print("\n[Part E] Wire-coded low-bit & entropy frontier (n=500 COCO val2017, true FP32 baseline)...")
    imgs = _load_images(COCO_VAL_DIR, limit=500, seed=42)

    configs = [
        # (name, bits, per_channel, tau, adaptive_pct, codec, bitpack, zstd_level)
        ("SFP-Dense-INT8 (uncoded)", 8, False, 0.05, None, "none", False, 3),
        ("SFP-Dense-INT8 + zstd-3", 8, False, 0.05, None, "zstd", False, 3),
        ("SFP-Dense-INT8 + zstd-19", 8, False, 0.05, None, "zstd", False, 19),
        ("SFP-Dense-INT8 + LZMA", 8, False, 0.05, None, "lzma", False, 3),
        ("SFP-6bPT + zstd-3", 6, False, 0.05, None, "zstd", False, 3),
        ("SFP-6bPC-Pack (UDP/PFTP)", 6, True, 0.05, None, "none", True, 3),
        ("SFP-6bPC-zstd (recommended)", 6, True, 0.05, None, "zstd", False, 3),
        ("SFP-6bPC-zstd (adaptive P7)", 6, True, 0.0, 7.0, "zstd", False, 3),
        ("SFP-6bPC-LZMA (offline min)", 6, True, 0.05, None, "lzma", False, 3),
        ("SFP-4bPC-Pack", 4, True, 0.05, None, "none", True, 3),
        ("SFP-4bPC + zstd-3", 4, True, 0.05, None, "zstd", False, 3),
        ("SFP-4bPT + zstd-3 (caution)", 4, False, 0.05, None, "zstd", False, 3),
    ]

    metrics_g: dict[str, list[dict[str, Any]]] = {c[0]: [] for c in configs}
    metrics_h: dict[str, list[dict[str, Any]]] = {c[0]: [] for c in configs}
    wire_kib: dict[str, list[float]] = {c[0]: [] for c in configs}
    enc_ms: dict[str, list[float]] = {c[0]: [] for c in configs}
    hdr_bytes: dict[str, int] = {}

    # Note: for lossless entropy codecs on identical quantized codes, reuse deq detections!
    t0 = time.perf_counter()
    for idx, p in enumerate(imgs):
        bgr = cv2.imread(str(p))
        lb, meta = ec.letterbox_image(bgr, new_shape=640, stride=32, auto=True)
        x = ec.bgr_to_model_tensor(lb, device=DEVICE)
        bb = ec.run_ultralytics_backbone(net, x, split_info)
        ohw, lhw, phw = (meta["orig_h"], meta["orig_w"]), (meta["lb_h"], meta["lb_w"]), (meta["pad_h"], meta["pad_w"])
        base = ec.run_ultralytics_neckhead(net, bb, split_info, conf=0.25, iou=0.7, orig_shape=ohw, lb_shape=lhw, pad_hw=phw)

        q_cache: dict[tuple, dict[int, dict[str, Any]]] = {}
        det_cache: dict[tuple, tuple[dict[str, Any], dict[str, Any]]] = {}

        for name, bits, pc, tau, apct, codec, bp, zlvl in configs:
            qkey = (bits, pc, tau, apct)
            if qkey not in q_cache:
                q_cache[qkey] = {
                    lid: ec.compress_sfp_tensor(t, tau=tau, bits=bits, per_channel=pc, adaptive_pct=apct)
                    for lid, t in bb.items()
                }
                deq_map = {lid: q_cache[qkey][lid]["deq"] for lid in bb}
                dets = ec.run_ultralytics_neckhead(net, deq_map, split_info, conf=0.25, iou=0.7, orig_shape=ohw, lb_shape=lhw, pad_hw=phw)
                det_cache[qkey] = (
                    ec.compute_detection_metrics(base, dets, mode="greedy"),
                    ec.compute_detection_metrics(base, dets, mode="hungarian"),
                )

            mg, mh = det_cache[qkey]
            metrics_g[name].append(mg)
            metrics_h[name].append(mh)

            # Time wire serialization on all 500 images for fast codecs, first 100 for slow LZMA/zstd-19
            run_wire = (codec in ("none", "zstd") and zlvl <= 3) or (idx < 100)
            if run_wire:
                ts = time.perf_counter()
                _, bd = ec.serialize_sfp_packet(
                    q_cache[qkey], meta["orig_h"], meta["orig_w"], meta["pad_h"], meta["pad_w"],
                    bits=bits, per_channel=pc, codec=codec, bitpack=bp, zstd_level=zlvl,
                )
                enc_ms[name].append((time.perf_counter() - ts) * 1000.0)
                wire_kib[name].append(bd["total_bytes"] / 1024.0)
                hdr_bytes[name] = int(bd["header_bytes"] + bd["metadata_bytes"])

        if (idx + 1) % 100 == 0:
            print(f"  wire-frontier progress: {idx + 1}/{len(imgs)} ({time.perf_counter() - t0:.1f}s)")

    out_rows = []
    for name, bits, pc, tau, apct, codec, bp, zlvl in configs:
        ag = ec.aggregate_detection_metrics(metrics_g[name])
        ah = ec.aggregate_detection_metrics(metrics_h[name])
        r = {
            "config": name,
            "bits": bits,
            "per_channel": pc,
            "tau": tau,
            "adaptive_pct": apct,
            "codec": codec,
            "bitpack": bp,
            "zstd_level": zlvl if codec == "zstd" else None,
            "n_wire_measured": len(wire_kib[name]),
            "mean_wire_kib": round(float(np.mean(wire_kib[name])), 1),
            "std_wire_kib": round(float(np.std(wire_kib[name], ddof=1)), 1),
            "hdr_meta_bytes": hdr_bytes[name],
            "mean_serialize_ms_cpu": round(float(np.mean(enc_ms[name])), 2),
            "micro_precision_pct": round(ah["micro_precision"] * 100.0, 2),
            "micro_recall_pct": round(ah["micro_recall"] * 100.0, 2),
            "micro_f1_pct": round(ah["micro_f1"] * 100.0, 2),
            "fidelity_greedy_pct": round(ag["fidelity"]["mean"] * 100.0, 2),
            "fidelity_hungarian_pct": round(ah["fidelity"]["mean"] * 100.0, 2),
            "fidelity_sym_pct": round(ah["fidelity_sym"]["mean"] * 100.0, 2),
            "mean_conf_delta": round(ah["mean_conf_delta"]["mean"], 4),
        }
        out_rows.append(r)
        print(
            f"  {name:<30s} | wire={r['mean_wire_kib']:5.1f} KiB ({r['hdr_meta_bytes']:4d}B hdr) | "
            f"ser={r['mean_serialize_ms_cpu']:6.2f} ms | F1={r['micro_f1_pct']:5.2f}% | "
            f"F_sym={r['fidelity_sym_pct']:5.2f}% | |Fg-Fh|={abs(r['fidelity_greedy_pct']-r['fidelity_hungarian_pct']):.2f}"
        )

    return {"dataset": "COCO val2017 (n=500, seed=42, true FP32 baseline)", "configs": out_rows}


def main() -> None:
    print(f"B2 Reconciliations running on device={DEVICE}")
    y_model = YOLO(str(REPO / "yolov8n.pt"))
    net_v8 = y_model.model.to(DEVICE).eval()
    info_v8 = ec.discover_ultralytics_split(net_v8)

    t_all = time.perf_counter()
    part_a = run_part_a_tau_sweep(net_v8, info_v8)
    part_b = run_part_b_int8_resilience()
    part_c = run_part_c_ablation(net_v8, info_v8)
    part_d = run_part_d_activation_dists()
    part_e = run_part_e_wire_frontier(net_v8, info_v8)

    payload = {
        "device": DEVICE,
        "elapsed_seconds": round(time.perf_counter() - t_all, 1),
        "part_a_tau_sweep_train2017": part_a,
        "part_b_int8_resilience_n50": part_b,
        "part_c_layer_ablation_n100": part_c,
        "part_d_activation_distributions": part_d,
        "part_e_wire_and_lowbit_frontier_n500": part_e,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[DONE in {payload['elapsed_seconds']}s] Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
