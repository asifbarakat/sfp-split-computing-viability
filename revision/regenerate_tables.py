"""Rebuild revision table bodies from anonymized measurements."""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent
# Search the two logging dirs plus the repo root (validate_coco_val2017.py writes its
# JSON to the root).
RESULT_DIRS = [REPO / "pi5_results", REPO / "pi5_results_from_pi", REPO]
OUT_DIR = REPO / "generated" / "tables"

MATCHED_PATH = REPO / "pi5_results" / "b3_matched.json"
MATCHED = json.loads(MATCHED_PATH.read_text(encoding="utf-8"))
WIRE = {(r["dataset"], r["path"]): r for r in MATCHED["wire"]}
SFP_KEYS = {"sfp_6bpc_zstd": "s6", "sfp_4bpc_zstd": "s4"}


def with_matched_wire(data: dict) -> dict:
    """Overlay full-set payloads only for YOLOv8n, leaving archival sweeps intact."""
    for mode, key in SFP_KEYS.items():
        r = WIRE["coco", key]
        data["modes"][mode].update(mean_wire_kib=r["mean_KiB"], std_wire_kib=r["sd_KiB"])
    return data

# --------------------------------------------------------------------------- #
# Log discovery
# --------------------------------------------------------------------------- #
def newest_log(script: str) -> Path | None:
    """Return the newest ``<script>_<timestamp>.json`` across all result dirs."""
    candidates: list[Path] = []
    for d in RESULT_DIRS:
        if d.is_dir():
            candidates.extend(d.glob(f"{script}_*.json"))
    if not candidates:
        return None
    # Filenames embed a sortable timestamp (YYYYMMDD_HHMMSS); fall back to mtime.
    return max(candidates, key=lambda p: (p.stem, p.stat().st_mtime))


def load(script: str) -> tuple[dict | None, Path | None]:
    path = newest_log(script)
    if path is None:
        return None, None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh), path


def provenance(path: Path) -> str:
    return f"% Source: {path.relative_to(REPO).as_posix()} (regenerated {datetime.now():%Y-%m-%d %H:%M})"


def missing(table: str, script: str) -> str:
    return (
        f"% [{table}] SOURCE LOG NOT FOUND for script '{script}'.\n"
        f"% This table is currently hand-maintained; verify its numbers manually.\n"
    )


# --------------------------------------------------------------------------- #
# Table generators -- each returns (latex_body, drift_notes)
# --------------------------------------------------------------------------- #
def gen_jpeg() -> tuple[str, list[str]]:
    """Unified pixel-codec benchmark on matched 640 LetterBox geometry (b3_unified_codecs.json)."""
    p = REPO / "pi5_results" / "b3_unified_codecs.json"
    if not p.exists():
        return missing("tab:jpeg", "b3_unified_codecs"), []
    d = json.loads(p.read_text(encoding="utf-8"))
    rows = [provenance(p), "% Full 5,000-image COCO val2017 (matched 640 LetterBox):"]
    p8 = REPO / "pi5_results" / "e2e_coco_yolov8n.json"
    if p8.exists():
        d8 = with_matched_wire(json.loads(p8.read_text(encoding="utf-8")))
        m6 = d8["modes"]["sfp_6bpc_zstd"]
        o6 = m6["operational_conf025"]
        rows.append(
            f"\\textbf{{SFP-6bPC-zstd (ours, $N{{=}}5{{,}}000$)}} & \\textbf{{{m6['mean_wire_kib']:.1f}}} & "
            f"\\textbf{{4.68}} & \\textbf{{{m6['coco_gt']['map50']:.4f} ({_fmt_delta(m6['delta_map50'])})}} & "
            f"\\textbf{{{m6['coco_gt']['map5095']:.4f} ({_fmt_delta(m6['delta_map5095'])})}} & "
            f"\\textbf{{{o6['micro_f1']*100:.2f}\\%}} & \\textbf{{{o6['fidelity_sym']['mean']*100:.2f}\\%}} \\\\"
        )
    for k in ("jpeg_q85", "jpeg_q75", "jpeg_q50"):
        v = d["full_jpeg_master"][k]
        op = v["operational_conf025"]
        enc = d["codec_sweep"][k]["mean_enc_ms_cpu"]
        rows.append(
            f"{v['label']} ($N{{=}}5{{,}}000$) & {v['mean_kib']:.1f} & {enc:.2f} & "
            f"{v['coco_gt']['map50']:.4f} ({_fmt_delta(v['delta_map50'])}) & "
            f"{v['coco_gt']['map5095']:.4f} ({_fmt_delta(v['delta_map5095'])}) & "
            f"{op['micro_f1']*100:.2f}\\% & {op['fidelity_sym']['mean']*100:.2f}\\% \\\\"
        )
    rows.append("\\midrule")
    rows.append("% n=500 seeded all-intra video & low-quality JPEG sweep (baseline mAP@50=0.5423 / 0.3933):")
    for k in ("jpeg_q30", "jpeg_q15", "h264_crf18", "h264_crf24", "h264_crf30", "h264_crf34",
              "h265_crf18", "h265_crf24", "h265_crf30", "h265_crf34"):
        if k not in d["codec_sweep"]:
            continue
        v = d["codec_sweep"][k]
        op = v["operational_conf025"]
        rows.append(
            f"{v['label']} ($n{{=}}500$) & {v['mean_kib']:.1f} & {v['mean_enc_ms_cpu']:.1f} & "
            f"{v['coco_gt']['map50']:.4f} ({_fmt_delta(v['delta_map50'])}) & "
            f"{v['coco_gt']['map5095']:.4f} ({_fmt_delta(v['delta_map5095'])}) & "
            f"{op['micro_f1']*100:.2f}\\% & {op['fidelity_sym']['mean']*100:.2f}\\% \\\\"
        )
    return "\n".join(rows), []


def gen_ablation() -> tuple[str, list[str]]:
    p = REPO / "pi5_results" / "b2_reconciliations.json"
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        rows = [provenance(p)]
        for s in d["part_c_layer_ablation_n100"]["scenarios"]:
            rows.append(
                f"{s['scenario']} & {s['mean_dets']:.2f} & {s['micro_f1_pct']:.2f}\\% & "
                f"{s['fidelity_sym_pct']:.1f} $\\pm$ {s['fidelity_sym_sd']:.1f}\\% & "
                f"{s['any_dets_pct']:.1f}\\% & {s['status']} \\\\"
            )
        return "\n".join(rows), []
    return missing("tab:ablation", "b2_reconciliations"), []


def gen_packetloss() -> tuple[str, list[str]]:
    """Realistic Gilbert-Elliott burst packet loss & concealment over <=1,228 B UDP/PFTP (B4 / R4.8)."""
    p = REPO / "pi5_results" / "b4_pftp_packet_loss.json"
    if not p.exists():
        return missing("tab:packetloss", "b4_pftp_packet_loss"), []
    d = json.loads(p.read_text(encoding="utf-8"))
    b1 = {r["loss_pct"]: r for r in d["gilbert_elliott_burst_grid_zero_fill"]["1"]}
    b5 = {r["loss_pct"]: r for r in d["gilbert_elliott_burst_grid_zero_fill"]["5"]}
    b10 = {r["loss_pct"]: r for r in d["gilbert_elliott_burst_grid_zero_fill"]["10"]}
    sp = {r["loss_pct"]: r for r in d["concealment_comparison_lb5"]["spatial"]}
    tp = {r["loss_pct"]: r for r in d["concealment_comparison_lb5"]["temporal"]}
    rows = [provenance(p)]
    for lp in sorted(b5.keys()):
        rows.append(
            f"{lp:.0f}\\% & {b1[lp]['micro_f1_pct']:.2f}\\% & "
            f"{b5[lp]['micro_f1_pct']:.2f}\\% / {b5[lp]['fidelity_sym_pct']:.2f}\\% & "
            f"{b10[lp]['micro_f1_pct']:.2f}\\% & "
            f"{sp[lp]['micro_f1_pct']:.2f}\\% & "
            f"\\textbf{{{tp[lp]['micro_f1_pct']:.2f}\\% / {tp[lp]['fidelity_sym_pct']:.2f}\\%}} \\\\"
        )
    return "\n".join(rows), []


def gen_sweep() -> tuple[str, list[str]]:
    p = REPO / "pi5_results" / "b2_reconciliations.json"
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        rows = [provenance(p)]
        for r in d["part_a_tau_sweep_train2017"]["rows"]:
            tau_v = float(r["tau"])
            # Strictly align table status labels with Sec. 4.2 & Fig. 3 zone definitions
            status_lbl = (
                "Safe (deployed)" if abs(tau_v - 0.05) < 1e-9 else (
                    "Safe" if tau_v <= 0.07 + 1e-9 else (
                        "Marginal" if tau_v <= 0.20 + 1e-9 else "Failure"
                    )
                )
            )
            line = (
                f"{tau_v:.2f} & {r['avg_sparsity_pct']:.1f}\\% & {r['mean_dets']:.2f} & "
                f"{r['std_dets']:.2f} & {r['micro_f1_pct']:.2f}\\% & {r['fidelity_sym_pct']:.2f}\\% & "
                f"{status_lbl} \\\\"
            )
            if abs(r["tau"] - 0.05) < 1e-9:
                line = "\\textbf{" + line.replace(" & ", "} & \\textbf{").replace(" \\\\", "} \\\\")
            rows.append(line)
        return "\n".join(rows), []
    return missing("tab:sweep", "b2_reconciliations"), []


def gen_ordering() -> tuple[str, list[str]]:
    data, path = load("simulate_combined_pipeline")
    if not data:
        return missing("tab:ordering", "simulate_combined_pipeline"), []
    res = data["results"]
    drift = []
    trap = res.get("physics_trap", {})
    payload = res.get("payload_sizes", {})
    note = (
        f"% payload_sizes from log: fp16={payload.get('fp16_kb')}KB, "
        f"int8={payload.get('int8_kb')}KB, raw_uncompressed={payload.get('raw_jpeg_kb')}KB; "
        f"deq-then-thr convergence: wrong={trap.get('wrong_order_mean_sparsity')}% vs right={trap.get('correct_order_mean_sparsity')}%"
    )
    body = "\n".join([provenance(path), note])
    return body, []


def gen_int8() -> tuple[str, list[str]]:
    p = REPO / "pi5_results" / "b2_reconciliations.json"
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        rows = [provenance(p)]
        for m in d["part_b_int8_resilience_n50"]["models"]:
            d8 = m["dense_int8"]
            d6 = m["sfp_6bpc_zstd"]
            rows.append(
                f"{m['model']} & {d8['mean_wire_kib']:.1f} & {d8['micro_f1_pct']:.2f}\\% & "
                f"{d6['mean_wire_kib']:.1f} & {d6['micro_f1_pct']:.2f}\\% & {d6['fidelity_sym_pct']:.2f}\\% \\\\"
            )
        return "\n".join(rows), []
    return missing("tab:int8", "b2_reconciliations"), []


def gen_entropy_v3() -> tuple[str, list[str]]:
    p = REPO / "pi5_results" / "b2_reconciliations.json"
    if not p.exists():
        return missing("tab:entropy", "b2_reconciliations"), []
    d = json.loads(p.read_text(encoding="utf-8"))
    rows = [provenance(p)]
    for c in d["part_e_wire_and_lowbit_frontier_n500"]["configs"]:
        line = (
            f"{c['config']} & {c['mean_wire_kib']:.1f} $\\pm$ {c['std_wire_kib']:.1f} & "
            f"{c['hdr_meta_bytes']:,} & {c['mean_serialize_ms_cpu']:.2f} & "
            f"{c['micro_f1_pct']:.2f}\\% & {c['fidelity_sym_pct']:.2f}\\% \\\\"
        )
        if "recommended" in c["config"]:
            line = "\\textbf{" + line.replace(" & ", "} & \\textbf{").replace(" \\\\", "} \\\\")
        rows.append(line)
    return "\n".join(rows), []


def _fmt_delta(v: float) -> str:
    return f"$+{v:.4f}$" if v >= 0 else f"$-{abs(v):.4f}$"


def gen_multiarch_e2e() -> tuple[str, list[str]]:
    """Multi-family 5,000-image COCO val2017 E2E GT mAP + operational table (B2 / R4.3, R4.4)."""
    # Standardize Edge/Server param splits from unfused architectural spec (b0_model_geometry.json)
    # so Tables 5, 6, 7, and 8 agree to 0.01M (zero Conv+BN fuse() rounding drift).
    b0_params: dict[str, tuple[float, float]] = {}
    p_b0 = REPO / "pi5_results" / "b0_model_geometry.json"
    if p_b0.exists():
        b0_data = json.loads(p_b0.read_text(encoding="utf-8"))
        b0_map = {
            "YOLOv8n": ["yolov8n"],
            "YOLOv5nu (pre-Upsample [4,6,10])": ["yolov5nu"],
            "YOLO11n": ["yolo11n"],
            "EfficientDet-D0": ["effdet_d0_512", "effdet_d0_640"],
            "Faster R-CNN-MobileNetV3-Large-FPN": ["mnv3_fpn_800", "mnv3_fpn_640"],
            "Faster R-CNN-MobileNetV3-Large-320-FPN": ["mnv3_320"],
            "RetinaNet-R50-FPN": ["retinanet_r50"],
            "Faster R-CNN-R50-FPN": ["fasterrcnn_r50"],
        }
        for m in b0_data["models"]:
            for k in b0_map.get(m["name"], []):
                b0_params[k] = (m["edge_params"] / 1e6, m["server_params"] / 1e6)

    order = [
        ("yolov8n", "YOLOv8n (640 LB)"),
        ("yolov5nu", "YOLOv5nu [4,6,10] (640 LB)"),
        ("yolo11n", "YOLO11n (640 LB)"),
        ("effdet_d0_512", "EfficientDet-D0 (nat.\\ 512)"),
        ("effdet_d0_640", "EfficientDet-D0 (ctrl.\\ 640)"),
        ("mnv3_fpn_800", "Faster R-CNN-MNv3 (nat.\\ 800)"),
        ("mnv3_fpn_640", "Faster R-CNN-MNv3 (ctrl.\\ 640)"),
        ("mnv3_320", "Faster R-CNN-MNv3-320 (nat.)"),
        ("retinanet_r50", "RetinaNet-R50-FPN (nat.\\ 800)"),
        ("fasterrcnn_r50", "Faster R-CNN-R50-FPN (nat.\\ 800)"),
    ]
    rows = []
    for key, label in order:
        p = REPO / "pi5_results" / f"e2e_coco_{key}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if key == "yolov8n":
            with_matched_wire(d)
        b = d["baseline_fp32"]
        m8 = d["modes"]["sfp_dense_int8"]
        m6 = d["modes"]["sfp_6bpc_zstd"]
        mp = d["modes"]["sfp_6bpc_p7"]
        ep, sp = b0_params.get(key, (d["edge_params"] / 1e6, d["server_params"] / 1e6))
        rows.append(
            f"{label} & {ep:.2f}/{sp:.2f} & "
            f"{b['map50']:.4f} / {b['map5095']:.4f} & "
            f"{m8['mean_wire_kib']:.1f} & {_fmt_delta(m8['delta_map50'])} & "
            f"{m6['mean_wire_kib']:.1f} & {_fmt_delta(m6['delta_map50'])} / {_fmt_delta(m6['delta_map5095'])} & "
            f"{m6['operational_conf025']['micro_f1']*100:.2f}\\% & "
            f"{_fmt_delta(mp['delta_map50'])} \\\\"
        )
    if not rows:
        return missing("tab:multiarch_e2e", "eval_multi_arch_e2e"), []
    return "\n".join([f"% Source: pi5_results/e2e_coco_*.json (N=5,000 COCO val2017)", *rows]), []


def gen_quant_v3() -> tuple[str, list[str]]:
    """5,000-image YOLOv8n quantization frontier (B2 / R4.4, R4.5)."""
    p = REPO / "pi5_results" / "e2e_coco_yolov8n.json"
    if not p.exists():
        return missing("tab:quant", "eval_multi_arch_e2e"), []
    d = with_matched_wire(json.loads(p.read_text(encoding="utf-8")))
    rows = [provenance(p)]
    for mk in ("sfp_dense_int8", "sfp_6bpc_zstd", "sfp_6bpc_p7", "sfp_mixed_864", "sfp_4bpc_zstd", "sfp_4bpt_zstd"):
        if mk not in d["modes"]:
            continue
        mv = d["modes"][mk]
        op = mv["operational_conf025"]
        lbl = mv["label"].replace("tau=0.05", "$\\tau{=}0.05$")
        line = (
            f"{lbl} & {mv['mean_wire_kib']:.1f} & "
            f"{mv['coco_gt']['map50']:.4f} ({_fmt_delta(mv['delta_map50'])}) & "
            f"{mv['coco_gt']['map5095']:.4f} ({_fmt_delta(mv['delta_map5095'])}) & "
            f"{mv['coco_gt']['ap_s']:.4f} ({_fmt_delta(mv['delta_ap_s'])}) & "
            f"{op['micro_f1']*100:.2f}\\% & {op['fidelity_sym']['mean']*100:.2f}\\% \\\\"
        )
        if mk == "sfp_6bpc_zstd":
            line = "\\textbf{" + line.replace(" & ", "} & \\textbf{").replace(" \\\\", "} \\\\")
        rows.append(line)
    return "\n".join(rows), []


def gen_perclass_v3() -> tuple[str, list[str]]:
    """6 surveillance classes + 5 worst of 80 COCO classes for YOLOv8n SFP-6bPC-zstd (R4.4)."""
    p = REPO / "pi5_results" / "e2e_coco_yolov8n.json"
    if not p.exists():
        return missing("tab:perclass", "eval_multi_arch_e2e"), []
    d = json.loads(p.read_text(encoding="utf-8"))
    cb = d["modes"]["sfp_6bpc_zstd"]["class_breakdown"]
    rows = [provenance(p), "% Surveillance 6 classes:"]
    for cname in ("person", "bicycle", "car", "motorcycle", "bus", "truck"):
        r = cb["surveillance_6"][cname]
        rows.append(
            f"{cname.title()} & {r['base_map50']:.4f} & {r['comp_map50']:.4f} & {_fmt_delta(r['delta_map50'])} & "
            f"{r['base_map5095']:.4f} & {r['comp_map5095']:.4f} & {_fmt_delta(r['delta_map5095'])} \\\\"
        )
    rows.append("\\midrule")
    rows.append("% Worst 5 of all 80 COCO classes by mAP@50 delta:")
    for r in cb["worst_5_of_80_by_map50_delta"]:
        rows.append(
            f"{r['class'].title()} (worst-5) & {r['base_map50']:.4f} & {r['comp_map50']:.4f} & {_fmt_delta(r['delta_map50'])} & "
            f"{r['base_map5095']:.4f} & {r['comp_map5095']:.4f} & {_fmt_delta(r['delta_map5095'])} \\\\"
        )
    return "\n".join(rows), []


def gen_throttle_and_models() -> tuple[str, list[str]]:
    """tab:throttle -- Verified Stock vs Throttled Pi 5 5-detector scaling (b4_pi5_compute_*.json)."""
    ps = REPO / "pi5_results_from_pi" / "b4_pi5_compute_stock.json"
    pt = REPO / "pi5_results_from_pi" / "b4_pi5_compute_throttled.json"
    if not (ps.exists() and pt.exists()):
        return missing("tab:throttle", "b4_pi5_compute_stock/throttled"), []
    ds = json.loads(ps.read_text(encoding="utf-8"))["detectors"]
    dt = json.loads(pt.read_text(encoding="utf-8"))["detectors"]
    specs = [
        ("yolov8n", "YOLOv8n (640)", "full_detector_plus_nms"),
        ("yolov5nu", "YOLOv5nu (640)", "full_detector_plus_nms"),
        ("yolo11n", "YOLO11n (640)", "full_detector_plus_nms"),
        ("effdet_d0_512", "EfficientDet-D0 (nat.\\ 512)", "full_detector"),
        ("effdet_d0_640", "EfficientDet-D0 (ctrl.\\ 640)", "full_detector"),
        ("mnv3_fpn_640", "Faster R-CNN-MNv3 (ctrl.\\ 640)", "full_detector"),
        ("mnv3_fpn_800", "Faster R-CNN-MNv3 (nat.\\ 800)", "full_detector"),
    ]
    rows = [provenance(ps), provenance(pt)]
    for k, lbl, full_k in specs:
        s_full = ds[k][full_k]["mean_ms"]
        s_sfp = ds[k]["edge_backbone_plus_6bpc_zstd"]["mean_ms"]
        t_full = dt[k][full_k]["mean_ms"]
        t_sfp = dt[k]["edge_backbone_plus_6bpc_zstd"]["mean_ms"]
        slow = t_sfp / s_sfp
        fps_t = 1000.0 / t_sfp
        save_pct = (1.0 - t_sfp / t_full) * 100.0
        rows.append(
            f"{lbl} & {s_full:,.1f} / {s_sfp:,.1f} & {t_full:,.1f} / {t_sfp:,.1f} & "
            f"{slow:.2f}$\\times$ & {save_pct:.1f}\\% & {fps_t:.2f} \\\\"
        )
    return "\n".join(rows), []


def gen_multiimage() -> tuple[str, list[str]]:
    """tab:multiimage -- full 5,000-image COCO val2017 validation (Rule-3 zero-oracle-mask e2e_coco_yolov8n.json)."""
    p = REPO / "pi5_results" / "e2e_coco_yolov8n.json"
    if not p.exists():
        return missing("tab:multiimage", "eval_multi_arch_e2e"), ["tab:multiimage missing e2e_coco_yolov8n.json"]
    d = with_matched_wire(json.loads(p.read_text(encoding="utf-8")))
    b = d["baseline_fp32"]
    m8 = d["modes"]["sfp_dense_int8"]
    m6 = d["modes"]["sfp_6bpc_zstd"]
    o8, o6 = m8["operational_conf025"], m6["operational_conf025"]
    n = d["n_images"]
    rows = [
        provenance(p),
        f"Mean Wire Payload (KiB) & --- & {m8['mean_wire_kib']:.1f} $\\pm$ {m8['std_wire_kib']:.1f} & \\textbf{{{m6['mean_wire_kib']:.1f} $\\pm$ {m6['std_wire_kib']:.1f}}} \\\\",
        f"Matched TP / Surplus FP / Missed FN & {o8['total_base_dets']:,} / 0 / 0 & {o8['total_tp']:,} / {o8['total_fp']:,} / {o8['total_fn']:,} & {o6['total_tp']:,} / {o6['total_fp']:,} / {o6['total_fn']:,} \\\\",
        f"Micro Precision / Recall / $F_1$ & 100.0 / 100.0 / 100.0\\% & {o8['micro_precision']*100:.2f} / {o8['micro_recall']*100:.2f} / {o8['micro_f1']*100:.2f}\\% & \\textbf{{{o6['micro_precision']*100:.2f} / {o6['micro_recall']*100:.2f} / {o6['micro_f1']*100:.2f}\\%}} \\\\",
        f"Recall Fidelity $\\mathcal{{F}}$ [95\\% CI] & 100.0\\% & {o8['fidelity']['mean']*100:.2f}\\% [{(o8['fidelity']['mean']-o8['fidelity']['ci95'])*100:.2f},\\,{(o8['fidelity']['mean']+o8['fidelity']['ci95'])*100:.2f}] & {o6['fidelity']['mean']*100:.2f}\\% [{(o6['fidelity']['mean']-o6['fidelity']['ci95'])*100:.2f},\\,{(o6['fidelity']['mean']+o6['fidelity']['ci95'])*100:.2f}] \\\\",
        f"Symmetric Fidelity $\\mathcal{{F}}_{{\\text{{sym}}}}$ [95\\% CI] & 100.0\\% & {o8['fidelity_sym']['mean']*100:.2f}\\% [{(o8['fidelity_sym']['mean']-o8['fidelity_sym']['ci95'])*100:.2f},\\,{(o8['fidelity_sym']['mean']+o8['fidelity_sym']['ci95'])*100:.2f}] & \\textbf{{{o6['fidelity_sym']['mean']*100:.2f}\\% [{(o6['fidelity_sym']['mean']-o6['fidelity_sym']['ci95'])*100:.2f},\\,{(o6['fidelity_sym']['mean']+o6['fidelity_sym']['ci95'])*100:.2f}]}} \\\\",
        f"Mean Matched IoU / Conf $\\Delta$ & 1.0000 / 0.0000 & {o8['mean_matched_iou']['mean']:.4f} / {o8['mean_conf_delta']['mean']:.4f} & {o6['mean_matched_iou']['mean']:.4f} / {o6['mean_conf_delta']['mean']:.4f} \\\\",
        f"High Fidelity ($\\mathcal{{F}} \\geq 90\\%$) & {n:,}/{n:,} (100\\%) & {round(o8['high_fidelity_ge90_frac']*n):,}/{n:,} ({o8['high_fidelity_ge90_frac']*100:.1f}\\%) & {round(o6['high_fidelity_ge90_frac']*n):,}/{n:,} ({o6['high_fidelity_ge90_frac']*100:.1f}\\%) \\\\",
        f"Agreement mAP@50 / 50:95 ($n{{=}}500$) & 1.0000 / 1.0000 & {m8['agreement_map_n500']['agreement_map50']:.4f} / {m8['agreement_map_n500']['agreement_map5095']:.4f} & {m6['agreement_map_n500']['agreement_map50']:.4f} / {m6['agreement_map_n500']['agreement_map5095']:.4f} \\\\",
        "\\midrule",
        f"COCO GT mAP@50 & {b['map50']:.4f} & {m8['coco_gt']['map50']:.4f} ({_fmt_delta(m8['delta_map50'])}) & \\textbf{{{m6['coco_gt']['map50']:.4f} ({_fmt_delta(m6['delta_map50'])})}} \\\\",
        f"COCO GT mAP@50:95 & {b['map5095']:.4f} & {m8['coco_gt']['map5095']:.4f} ({_fmt_delta(m8['delta_map5095'])}) & \\textbf{{{m6['coco_gt']['map5095']:.4f} ({_fmt_delta(m6['delta_map5095'])})}} \\\\",
        f"COCO GT $\\text{{AP}}_S$ / $\\text{{AP}}_M$ / $\\text{{AP}}_L$ & {b['ap_s']:.4f} / {b['ap_m']:.4f} / {b['ap_l']:.4f} & {m8['coco_gt']['ap_s']:.4f} / {m8['coco_gt']['ap_m']:.4f} / {m8['coco_gt']['ap_l']:.4f} & {m6['coco_gt']['ap_s']:.4f} / {m6['coco_gt']['ap_m']:.4f} / {m6['coco_gt']['ap_l']:.4f} \\\\",
    ]
    return "\n".join(rows), []


def gen_visdrone() -> tuple[str, list[str]]:
    """Blind VisDrone2019-DET-test-dev (1,610 imgs) summary table (B3 / R4.6)."""
    p = REPO / "pi5_results" / "b3_blind_visdrone.json"
    if not p.exists():
        return missing("tab:visdrone", "b3_blind_visdrone"), []
    d = json.loads(p.read_text(encoding="utf-8"))
    ft = d["finetuned_blind_test_dev"]
    b = ft["baseline_fp32"]
    rows = [
        provenance(p),
        f"FP32 Baseline (blind test-dev) & --- & {b['map50']:.4f} & {b['map5095']:.4f} & {b['ap_s']:.4f} & 100.0\\% & 100.0\\% \\\\",
    ]
    labels = [
        ("sfp_dense_int8", "SFP-Dense-INT8 ($\\tau{=}0.05$)"),
        ("sfp_6bpc_zstd", "\\textbf{SFP-6bPC-zstd ($\\tau{=}0.05$)}"),
        ("sfp_6bpc_p7", "SFP-6bPC-zstd (adaptive $P_7$)"),
        ("sfp_4bpc_zstd", "SFP-4bPC-zstd ($\\tau{=}0.05$)"),
        ("ablate_no_L4", "Ablation: Without Layer~4"),
    ]
    for mk, lbl in labels:
        mv = ft["modes"][mk]
        op = mv["operational_conf025"]
        wk = f"{mv['mean_wire_kib']:.1f}" if mv["mean_wire_kib"] is not None else "---"
        if mk in SFP_KEYS:
            wk = f"{WIRE['vd', SFP_KEYS[mk]]['mean_KiB']:.1f}"
        rows.append(
            f"{lbl} & {wk} & {mv['gt']['map50']:.4f} ({_fmt_delta(mv['delta_map50'])}) & "
            f"{mv['gt']['map5095']:.4f} ({_fmt_delta(mv['delta_map5095'])}) & "
            f"{mv['gt']['ap_s']:.4f} & {op['micro_f1']*100:.2f}\\% & {op['fidelity_sym']['mean']*100:.2f}\\% \\\\"
        )
    zs = d["zeroshot_coco_on_visdrone_control"]
    ae = MATCHED["observed"]["ae"]
    op = next(r for r in MATCHED["agreement"] if r["path"] == "ae")
    rows.append(
        f"Frozen task AE ($d=1$, $r=0.5$) & {WIRE['vd','ae']['mean_KiB']:.1f} & "
        f"{ae[0]:.4f} ({_fmt_delta(ae[0]-MATCHED['observed']['base'][0])}) & "
        f"{ae[1]:.4f} ({_fmt_delta(ae[1]-MATCHED['observed']['base'][1])}) & "
        f"{ae[2]:.4f} & {op['F1']*100:.2f}\\% & {op['Fsym']*100:.2f}\\% \\\\"
    )
    zb = zs["baseline_fp32_6_shared"]
    z6 = zs["modes"]["sfp_6bpc_zstd"]
    zop = z6["operational_conf025"]
    rows.append("\\midrule")
    rows.append(
        f"Zero-Shot Control (un-finetuned COCO, 6-cls) & --- & "
        f"{z6['gt_6_shared_classes']['map50']:.4f} ({_fmt_delta(z6['delta_map50'])}) & "
        f"{z6['gt_6_shared_classes']['map5095']:.4f} ({_fmt_delta(z6['delta_map5095'])}) & "
        f"{z6['gt_6_shared_classes']['ap_s']:.4f} & {zop['micro_f1']*100:.2f}\\% & {zop['fidelity_sym']['mean']*100:.2f}\\% \\\\"
    )
    return "\n".join(rows), []


def gen_visdrone_classes() -> tuple[str, list[str]]:
    """All 10 VisDrone per-class GT APs on blind test-dev (1,610 imgs; R4.4 & R4.6)."""
    p = REPO / "pi5_results" / "b3_blind_visdrone.json"
    if not p.exists():
        return missing("tab:visdrone_classes", "b3_blind_visdrone"), []
    d = json.loads(p.read_text(encoding="utf-8"))
    ft = d["finetuned_blind_test_dev"]
    bcls = ft["baseline_fp32"]["per_class"]
    ccls = ft["modes"]["sfp_6bpc_zstd"]["per_class_10"]
    rows = [provenance(p)]
    for cname, bv in bcls.items():
        cv = ccls[cname]
        rows.append(
            f"{cname.replace('-', '--').title()} & {bv['map50']:.4f} & {cv['map50']:.4f} & "
            f"{_fmt_delta(cv['map50'] - bv['map50'])} & {bv['map5095']:.4f} & {cv['map5095']:.4f} & "
            f"{_fmt_delta(cv['map5095'] - bv['map5095'])} \\\\"
        )
    return "\n".join(rows), []


def gen_map() -> tuple[str, list[str]]:
    """tab:map -- AWGN SNR sweep strictly on eval_core.py (b2_awgn_v3.json, 0.5172 FP32 baseline)."""
    p_v3 = REPO / "pi5_results" / "b2_awgn_v3.json"
    if p_v3.exists():
        d = json.loads(p_v3.read_text(encoding="utf-8"))
        b = d["fp32_baseline"]
        rows = [provenance(p_v3)]
        rows.append(f"FP32 Base & Uncompressed reference & {b['map50']:.4f} ($+0.0000$) & {b['map5095']:.4f} \\\\")
        rows.append("\\midrule")
        snr_labels = {
            100: "6-bit SFP, no added noise",
            20: "Mild synthetic AWGN (20 dB)",
            15: "Moderate synthetic AWGN (15 dB)",
            10: "Strong synthetic AWGN (10 dB)",
            5: "Severe synthetic AWGN (5 dB)",
        }
        for s in d["snr_curve"]:
            snr_i = int(s["snr_db"])
            snr_lbl = "$\\infty$" if snr_i >= 100 else str(snr_i)
            q_lbl = snr_labels.get(snr_i, f"Synthetic AWGN ({snr_i} dB)")
            rows.append(
                f"{snr_lbl} & {q_lbl} & "
                f"{s['map50']:.4f} ({_fmt_delta(s['delta_map50_vs_fp32'])}) & {s['map5095']:.4f} \\\\"
            )
        return "\n".join(rows), []
    data, path = load("eval_map_awgn")
    if not data:
        return missing("tab:map", "b2_awgn_v3"), []
    r = data["results"]
    quality = {100: "Perfect (no noise)", 20: "Good Wi-Fi", 15: "Degraded IoT",
               10: "Heavy static", 5: "Broken network"}
    rows = [provenance(path)]
    for s in r["awgn_sweep"]:
        snr = int(s["snr_db"])
        rows.append(f"{snr} & {quality.get(snr, '')} & {s['map50']:.4f} & --- \\\\")
    return "\n".join(rows), []


def gen_sensitivity_v3() -> tuple[str, list[str]]:
    """tab:sensitivity -- Weight sensitivity on eval_core.py N=5,000 (b2_sensitivity_v3.json)."""
    p = REPO / "pi5_results" / "b2_sensitivity_v3.json"
    if not p.exists():
        return missing("tab:sensitivity", "b2_sensitivity_v3"), []
    d = json.loads(p.read_text(encoding="utf-8"))["schemes"]
    meta = [
        ("40_40_20", "\\textbf{40 / 40 / 20 (Deployed)}", "\\textbf{Count/match balance}", True),
        ("33_33_33", "One-third each", "Equal metric weighting", False),
        ("50_50_0", "50 / 50 / 0", "Count and matching only", False),
    ]
    rows = [provenance(p)]
    for k, wlbl, rat, bold in meta:
        f_v = f"{d[k]['fidelity_mean_pct']:.2f}\\%"
        fs_v = f"{d[k]['fidelity_sym_mean_pct']:.2f}\\%"
        if bold:
            rows.append(f"{wlbl} & {rat} & \\textbf{{{f_v}}} & \\textbf{{{fs_v}}} \\\\")
        else:
            rows.append(f"{wlbl} & {rat} & {f_v} & {fs_v} \\\\")
    return "\n".join(rows), []


def gen_autoencoder() -> tuple[str, list[str]]:
    """tab:autoencoder -- leak-free 10k COCO train2017 streaming AE frontier (b3_streaming_ae.json)."""
    p = REPO / "pi5_results" / "b3_streaming_ae.json"
    if not p.exists():
        return missing("tab:autoencoder", "b3_streaming_ae"), []
    d = json.loads(p.read_text(encoding="utf-8"))
    rows = [provenance(p)]
    rows.append(provenance(MATCHED_PATH))
    pack_kib = {mk: f"{WIRE['coco', key]['uncoded_mean_KiB']:.1f}" for mk, key in SFP_KEYS.items()}
    p8 = REPO / "pi5_results" / "e2e_coco_yolov8n.json"
    if p8.exists():
        d8 = with_matched_wire(json.loads(p8.read_text(encoding="utf-8")))
        for mk, lbl in [("sfp_6bpc_zstd", "\\textbf{SFP-6bPC-zstd (0-param, $N{=}5\\text{k}$)}"),
                        ("sfp_4bpc_zstd", "\\textbf{SFP-4bPC-zstd (0-param, $N{=}5\\text{k}$)}")]:
            m = d8["modes"][mk]
            op = m["operational_conf025"]
            rows.append(
                f"{lbl} & \\textbf{{0.0}} & \\textbf{{{pack_kib[mk]} / {m['mean_wire_kib']:.1f}}} & "
                f"\\textbf{{{m['coco_gt']['map50']:.4f} ({_fmt_delta(m['delta_map50'])})}} & "
                f"\\textbf{{{op['micro_f1']*100:.2f}\\%}} & \\textbf{{{op['fidelity_sym']['mean']*100:.2f}\\%}} \\\\"
            )
    rows.append("\\midrule")
    # Headline 5k Task-Aware AE first, then n=500 10k-trained frontier models
    h = d["headline_full_5000_coco"]
    hop = h["operational_conf025"]
    rows.append(
        f"Task-Aware AE ($d{{=}}1, r{{=}}0.5, N{{=}}5\\text{{k}}$) & {h.get('enc_param_kib', 1512.9):,.1f} & "
        f"{WIRE['coco','ae']['uncoded_mean_KiB']:.1f} / {WIRE['coco','ae']['mean_KiB']:.1f} & "
        f"{h['ae_gt']['map50']:.4f} ({_fmt_delta(h['delta_map50'])}) & "
        f"{hop['micro_f1']*100:.2f}\\% & {hop['fidelity_sym']['mean']*100:.2f}\\% \\\\"
    )
    rows.append("\\midrule")
    for r in d["frontier_models"]:
        op = r["operational_conf025"]
        obj_lbl = "Task-Aware AE" if r["objective"] == "task" else "Feature-MSE AE"
        rows.append(
            f"{obj_lbl} ($d{{=}}{r['depth']}, r{{=}}{r['ratio']}, n{{=}}500$) & {r['enc_param_kib']:,.1f} & "
            f"{r['raw_int8_wire_kib']:.1f} / {r['zstd3_wire_kib']:.1f} & "
            f"{r['ae_gt']['map50']:.4f} ({_fmt_delta(r['delta_map50'])}) & "
            f"{op['micro_f1']*100:.2f}\\% & {op['fidelity_sym']['mean']*100:.2f}\\% \\\\"
        )
    return "\n".join(rows), []


def gen_computetax() -> tuple[str, list[str]]:
    """tab:computetax -- Isolated Pi 5 ARM Cortex-A76 compression operator latency & RAM (b4_pi5_compute_*.json)."""
    ps = REPO / "pi5_results_from_pi" / "b4_pi5_compute_stock.json"
    pt = REPO / "pi5_results_from_pi" / "b4_pi5_compute_throttled.json"
    if not (ps.exists() and pt.exists()):
        return missing("tab:computetax", "b4_pi5_compute_stock/throttled"), ["tab:computetax missing b4_pi5_compute logs"]
    ops_s = json.loads(ps.read_text(encoding="utf-8"))["compression_operators"]
    ops_t = json.loads(pt.read_text(encoding="utf-8"))["compression_operators"]
    specs = [
        ("jpeg_q75", "JPEG Q75 (pixel encode)", "0.0~KiB", False),
        ("sfp_dense_int8", "\\textbf{SFP-Dense-INT8 (0-param)}", "\\textbf{0.0~KiB}", True),
        ("sfp_6bpc_pack", "SFP-6bPC-Pack (UDP/PFTP, 0-param)", "0.0~KiB", False),
        ("sfp_6bpc_zstd", "\\textbf{SFP-6bPC-zstd (Deployed, 0-param)}", "\\textbf{0.0~KiB}", True),
        ("sfp_6bpc_lzma", "SFP-6bPC-LZMA (offline min-byte)", "0.0~KiB", False),
        ("learned_ae_d1_r05", "Learned AE ($d{=}1, r{=}0.5$, conv.\\ only)", "1{,}512.9~KiB", False),
        ("learned_ae_d2_r05", "Learned AE ($d{=}2, r{=}0.5$, conv.\\ only)", "2{,}271.5~KiB", False),
        ("learned_ae_d3_r05", "Learned AE ($d{=}3, r{=}0.5$, conv.\\ only)", "3{,}030.1~KiB", False),
    ]
    rows = [provenance(ps), provenance(pt)]
    for k, lbl, ram_s, bold in specs:
        s, t = ops_s[k], ops_t[k]
        if bold:
            rows.append(
                f"{lbl} & \\textbf{{{s['mean_ms']:.2f}}} & \\textbf{{{s['p95_ms']:.2f}}} & "
                f"\\textbf{{{t['mean_ms']:.2f}}} & \\textbf{{{t['p95_ms']:.2f}}} & {ram_s} \\\\"
            )
        else:
            rows.append(
                f"{lbl} & {s['mean_ms']:.2f} & {s['p95_ms']:.2f} & "
                f"{t['mean_ms']:.2f} & {t['p95_ms']:.2f} & {ram_s} \\\\"
            )
    return "\n".join(rows), []


def gen_energy() -> tuple[str, list[str]]:
    """tab:energy -- Matched 640x640 Pi 5 PMIC idle-subtracted J/frame (b4_pi5_energy_*.json + optional patch)."""
    rows = []
    for p_idx, (prof, plbl) in enumerate([("stock", "Stock (4C@2.4G)"), ("throttled", "Throttled (2C@1.5G)")]):
        p = REPO / "pi5_results_from_pi" / f"b4_pi5_energy_{prof}.json"
        if not p.exists():
            return missing("tab:energy", f"b4_pi5_energy_{prof}"), [f"tab:energy missing {p.name}"]
        d = json.loads(p.read_text(encoding="utf-8"))
        p_patch = REPO / "pi5_results_from_pi" / f"b4_pi5_energy_patch_{prof}.json"
        d_patch = json.loads(p_patch.read_text(encoding="utf-8")) if p_patch.exists() else {}
        if p_idx > 0:
            rows.append("\\midrule")
        rows.append(provenance(p))
        if p_patch.exists():
            rows.append(provenance(p_patch))
        rows.append(f"% idle baseline ({prof}) = {d['idle_power_w']:.3f} W; temp {d['temp_start_c']}->{d['temp_end_c']} C")
        full_j = d["full_yolov8n"]["mean_dyn_j"]
        specs = [
            ("full_yolov8n", "Full YOLOv8n + JSON", d["full_yolov8n"], False),
            ("sfp_dense_int8", "SFP-Dense-INT8", d["sfp_dense_int8"], False),
            ("sfp_6bpc_zstd", "\\textbf{SFP-6bPC-zstd (Paired Ref.)}", d["sfp_6bpc_zstd"], False),
            ("sfp_4bpc_zstd", "SFP-4bPC-zstd", d["sfp_4bpc_zstd"], False),
            ("jpeg_q75", "JPEG Q75 encode", d["jpeg_q75"], False),
        ]
        if d_patch:
            specs.append(("sfp_6bpc_zstd_patch", "SFP-6bPC-zstd (30~s repl.)$^\\dagger$", d_patch["sfp_6bpc_zstd_anchor"], True))
            specs.append(("learned_ae_d1_trained", "Learned AE ($d{=}1$, trained)$^\\dagger$", d_patch["learned_ae_d1_trained"], True))
            specs.append(("jpeg_q85", "JPEG Q85 encode (30~s)$^\\dagger$", d_patch["jpeg_q85"], True))
        else:
            specs.append(("learned_ae_d1", "Learned AE ($d{=}1$, incl.\\ zstd)", d["learned_ae_d1"], False))
        for key, lbl, v, is_patch in specs:
            delta_pct = (v["mean_dyn_j"] / full_j - 1.0) * 100.0
            if key == "full_yolov8n":
                sav_str = "ref."
            elif is_patch:
                sav_str = f"{delta_pct:+.1f}\\%$^\\dagger$"
            else:
                sav_str = f"{delta_pct:+.1f}\\%"
            if key == "sfp_6bpc_zstd":
                rows.append(
                    f"{plbl} & {lbl} & \\textbf{{{v['mean_ms']:.1f}}} & \\textbf{{{v['mean_power_w']:.2f}}} & "
                    f"\\textbf{{{v['mean_dyn_j']:.3f} $\\pm$ {v['sd_dyn_j']:.3f}}} & \\textbf{{{sav_str}}} \\\\"
                )
            else:
                rows.append(
                    f"{plbl} & {lbl} & {v['mean_ms']:.1f} & {v['mean_power_w']:.2f} & "
                    f"{v['mean_dyn_j']:.3f} $\\pm$ {v['sd_dyn_j']:.3f} & {sav_str} \\\\"
                )
    return "\n".join(rows), []


def gen_five_constraint_hw() -> tuple[str, list[str]]:
    """tab_five_constraint -- R4.2/R4.3 Stage-2 5-Constraint Feasibility measured on Pi 5 + Ubuntu 26.04."""
    p_pi = REPO / "pi5_results_from_pi" / "b4_pi5_compute_stock.json"
    p_srv = REPO / "pi5_results" / "b5_ubuntu_single.json"
    if not (p_pi.exists() and p_srv.exists()):
        return missing("tab:five_constraint", "b4_pi5_compute_stock/b5_ubuntu_single"), []
    dpi = json.loads(p_pi.read_text(encoding="utf-8"))["detectors"]
    dsrv = json.loads(p_srv.read_text(encoding="utf-8"))
    specs = [
        ("YOLOv8n (640)", "yolov8n", "full_detector_plus_nms", "yolov8n_full_jpeg_plus_nms", "yolov8n_sfp_6bpc_zstd", "e2e_coco_yolov8n.json"),
        ("YOLOv5nu (640)", "yolov5nu", "full_detector_plus_nms", "yolov5nu_full", "yolov5nu_sfp_6bpc_zstd", "e2e_coco_yolov5nu.json"),
        ("YOLO11n (640)", "yolo11n", "full_detector_plus_nms", "yolo11n_full", "yolo11n_sfp_6bpc_zstd", "e2e_coco_yolo11n.json"),
        ("EfficientDet-D0 (512)", "effdet_d0_512", "full_detector", "effdet_d0_512_full", "effdet_d0_512_sfp_6bpc_zstd", "e2e_coco_effdet_d0_512.json"),
        ("Faster R-CNN-MNv3 (640)", "mnv3_fpn_640", "full_detector", "mnv3_fpn_640_full", "mnv3_fpn_640_sfp_6bpc_zstd", "e2e_coco_mnv3_fpn_640.json"),
        ("Faster R-CNN-MNv3 (800)", "mnv3_fpn_800", "full_detector", "mnv3_fpn_800_full", "mnv3_fpn_800_sfp_6bpc_zstd", "e2e_coco_mnv3_fpn_800.json"),
    ]
    rows = [provenance(p_pi), provenance(p_srv)]
    for lbl, pk, pfk, sfk, ssk, ef in specs:
        e_full = dpi[pk][pfk]["mean_ms"]
        e_sfp = dpi[pk]["edge_backbone_plus_6bpc_zstd"]["mean_ms"]
        e_rss = dpi[pk]["rss_mb"]
        s_full = dsrv[sfk]
        s_sfp = dsrv[ssk]
        spd = s_full["mean_lat_ms"] / s_sfp["mean_lat_ms"]
        ed = json.loads((REPO / "pi5_results" / ef).read_text(encoding="utf-8"))
        if ef == "e2e_coco_yolov8n.json":
            with_matched_wire(ed)
        m6 = ed["modes"]["sfp_6bpc_zstd"]
        rows.append(
            f"{lbl} & {e_sfp:,.1f} ({e_full:,.1f}) & {e_rss:.0f} & {m6['mean_wire_kib']:.1f} & "
            f"{s_sfp['mean_lat_ms']:,.1f} ({s_full['mean_lat_ms']:,.1f}, {spd:.2f}$\\times$) & "
            f"{s_sfp['mean_dyn_j_per_frame']:.2f} ({s_full['mean_dyn_j_per_frame']:.2f}) & "
            f"{_fmt_delta(m6['delta_map50'])} \\\\"
        )
    return "\n".join(rows), []


def _load_sustained_multicam() -> tuple[list[dict], float | None, list[Path]]:
    """Load ONLY the sustained 3x30 s campaign (b5_ubuntu_multicam_fine.json). Never silently mix with legacy 15 s runs."""
    p_fine = REPO / "pi5_results" / "b5_ubuntu_multicam_fine.json"
    if not p_fine.exists():
        return [], None, []
    d = json.loads(p_fine.read_text(encoding="utf-8"))
    idle_w = float(d["idle_pkg_w"]) if d.get("idle_pkg_w") is not None else None
    rows_sorted = sorted(d.get("rows", []), key=lambda r: (r["profile"], r["mode"], int(r["K_cameras"])))
    return rows_sorted, idle_w, [p_fine]


def _has_truncated_wall(row: dict) -> bool:
    """Return True if any trial violates physical minimum worker time completed*(dec+dnn)/(1000*W) > wall_s + 0.01."""
    for t in row.get("trials", []):
        svc_ms = float(t["decode_dequant_mean_ms"]) + float(t["dnn_nms_mean_ms"])
        min_wall = (int(t["completed_frames"]) * svc_ms / 1000.0) / float(t["workers"])
        if min_wall > float(t["wall_s"]) + 0.01:
            return True
    return False


def _dynamic_kmax(dmc: list[dict], prof: str, mode: str) -> tuple[int, bool]:
    """Return (highest tested K with 0.0% SLA misses across all trials, whether untested intermediate gap exists)."""
    sub = sorted([r for r in dmc if r["profile"] == prof and r["mode"] == mode], key=lambda r: int(r["K_cameras"]))
    if not sub:
        return 0, False
    ok = [int(r["K_cameras"]) for r in sub if float(r["sla_500ms_drop_pct"]) == 0.0]
    mx = max(ok) if ok else 0
    fails_above = [int(r["K_cameras"]) for r in sub if int(r["K_cameras"]) > mx and float(r["sla_500ms_drop_pct"]) > 0.0]
    # Mark wide gap (e.g., W8 SFP 32 -> 64) or untested ceiling so we never overclaim an exact maximum
    wide_gap = bool(fails_above and (min(fails_above) - mx) > 2) or (not fails_above and mx > 0)
    return mx, wide_gap


def gen_master_econ() -> tuple[str, list[str]]:
    """tab_master_econ -- R4.9 / Rule 7 Equivalent-Condition Master Table (YOLOv8n, Pi 5 + Dec 20 Ubuntu 26.04 + 5k COCO)."""
    p_en = REPO / "pi5_results_from_pi" / "b4_pi5_energy_stock.json"
    p_en_patch = REPO / "pi5_results_from_pi" / "b4_pi5_energy_patch_stock.json"
    p_srv = REPO / "pi5_results" / "b5_ubuntu_single.json"
    p_c8 = REPO / "pi5_results" / "e2e_coco_yolov8n.json"
    p_cd = REPO / "pi5_results" / "b3_unified_codecs.json"
    p_ae = REPO / "pi5_results" / "b3_streaming_ae.json"
    dmc, idle_w, mc_srcs = _load_sustained_multicam()
    if not all(x.exists() for x in (p_en, p_srv, p_c8, p_cd, p_ae)) or not dmc or idle_w is None:
        return missing("tab:master_econ", "B3/B4/B5 sustained logs"), ["tab:master_econ missing B3/B4/B5 logs or idle_w"]
    den = json.loads(p_en.read_text(encoding="utf-8"))
    den_patch = json.loads(p_en_patch.read_text(encoding="utf-8")) if p_en_patch.exists() else {}
    dsrv = json.loads(p_srv.read_text(encoding="utf-8"))
    dc8 = with_matched_wire(json.loads(p_c8.read_text(encoding="utf-8")))
    dcd = json.loads(p_cd.read_text(encoding="utf-8"))
    dae = json.loads(p_ae.read_text(encoding="utf-8"))["headline_full_5000_coco"]

    k4_j_n, _ = _dynamic_kmax(dmc, "W4_Pcores", "full_jpeg")
    k8_j_n, _ = _dynamic_kmax(dmc, "W8_4P4E", "full_jpeg")
    k4_s_n, _ = _dynamic_kmax(dmc, "W4_Pcores", "sfp_6bpc_zstd")
    k8_s_n, k8_s_gap = _dynamic_kmax(dmc, "W8_4P4E", "sfp_6bpc_zstd")
    k4_j, k8_j = str(k4_j_n), str(k8_j_n)
    k4_s = str(k4_s_n)
    k8_s = f"{k8_s_n}$^\\ddagger$" if k8_s_gap else str(k8_s_n)

    jq85 = dcd["full_jpeg_master"]["jpeg_q85"]
    jq75 = dcd["full_jpeg_master"]["jpeg_q75"]
    h264 = dcd["codec_sweep"]["h264_crf18"]
    m_d8 = dc8["modes"]["sfp_dense_int8"]
    m_6b = dc8["modes"]["sfp_6bpc_zstd"]
    m_4b = dc8["modes"]["sfp_4bpc_zstd"]

    # Primary paired stock Pi triplet (Full / SFP / JPEG Q75) + Dec 20 30 s patch (JPEG Q85 / Trained AE)
    e_full, e_j75 = den["full_yolov8n"], den["jpeg_q75"]
    e_j85 = den_patch.get("jpeg_q85")
    e_d8, e_6b, e_4b = den["sfp_dense_int8"], den["sfp_6bpc_zstd"], den["sfp_4bpc_zstd"]
    e_ae = den_patch.get("learned_ae_d1_trained", den["learned_ae_d1"])
    s_full = dsrv["yolov8n_full_jpeg_plus_nms"]
    s_j85 = dsrv.get("yolov8n_full_jpeg_q85_plus_nms")
    s_d8, s_6b, s_4b, s_ae = dsrv["yolov8n_sfp_dense_int8"], dsrv["yolov8n_sfp_6bpc_zstd"], dsrv["yolov8n_sfp_4bpc_zstd"], dsrv["yolov8n_learned_ae_d1_server"]

    # Sustained 3x30 s W=4 passing ceilings (trial-averaged dyn_j_per_frame directly from JSON)
    r_j_cap = next(r for r in dmc if r["profile"] == "W4_Pcores" and r["mode"] == "full_jpeg" and int(r["K_cameras"]) == k4_j_n)
    r_s_cap = next(r for r in dmc if r["profile"] == "W4_Pcores" and r["mode"] == "sfp_6bpc_zstd" and int(r["K_cameras"]) == k4_s_n)
    fj_srv = float(r_j_cap["dyn_j_per_frame"])
    fs_srv = float(r_s_cap["dyn_j_per_frame"])

    rows = [provenance(p_en), provenance(p_srv)] + [provenance(s) for s in mc_srcs]
    if p_en_patch.exists():
        rows.append(provenance(p_en_patch))
    rows.append(
        f"Full-Edge YOLOv8n + JSON probe & 0.14 & $+0.0000$ / 100.0\\% & "
        f"{e_full['mean_ms']:.1f} / {e_full['mean_dyn_j']:.3f} & --- / --- & "
        f"{e_full['mean_dyn_j']:.2f} & 0.0 & Edge-bound \\\\"
    )
    rows.append(
        f"JPEG Q75 + Cloud ($W{{=}}1$ / $W4\\,K{{=}}{k4_j_n}$) & {jq75['mean_kib']:.1f} & {_fmt_delta(jq75['delta_map50'])} / {jq75['operational_conf025']['micro_f1']*100:.1f}\\% & "
        f"{e_j75['mean_ms']:.1f} / {e_j75['mean_dyn_j']:.3f} & {s_full['mean_lat_ms']:.1f} / {s_full['mean_dyn_j_per_frame']:.2f} ({fj_srv:.2f}) & "
        f"{e_j75['mean_dyn_j'] + s_full['mean_dyn_j_per_frame']:.2f} ({e_j75['mean_dyn_j'] + fj_srv:.2f}) & 0.0 & {k4_j} / {k8_j} \\\\"
    )
    if e_j85 is not None and s_j85 is not None:
        rows.append(
            f"JPEG Q85 + Cloud ($W{{=}}1$)$^\\dagger$ & {jq85['mean_kib']:.1f} & {_fmt_delta(jq85['delta_map50'])} / {jq85['operational_conf025']['micro_f1']*100:.1f}\\% & "
            f"{e_j85['mean_ms']:.1f} / {e_j85['mean_dyn_j']:.3f} & {s_j85['mean_lat_ms']:.1f} / {s_j85['mean_dyn_j_per_frame']:.2f} & "
            f"{e_j85['mean_dyn_j'] + s_j85['mean_dyn_j_per_frame']:.2f} & 0.0 & --- \\\\"
        )
    rows.append(
        f"H.264 CRF~18 + Cloud$^*$ & {h264['mean_kib']:.1f} & {_fmt_delta(h264['delta_map50'])} / {h264['operational_conf025']['micro_f1']*100:.1f}\\% & "
        f"---$^*$ & ---$^*$ & --- & 0.0 & ---$^*$ \\\\"
    )
    rows.append(
        f"Trained AE ($d{{=}}1, r{{=}}0.5$, zstd)$^\\dagger$ & {WIRE['coco','ae']['mean_KiB']:.1f} & {_fmt_delta(dae['delta_map50'])} / {dae['operational_conf025']['micro_f1']*100:.1f}\\% & "
        f"{e_ae['mean_ms']:.1f} / {e_ae['mean_dyn_j']:.3f} & {s_ae['mean_lat_ms']:.1f} / {s_ae['mean_dyn_j_per_frame']:.2f} & "
        f"{e_ae['mean_dyn_j'] + s_ae['mean_dyn_j_per_frame']:.2f} & 1{{,}}512.9 & --- \\\\"
    )
    rows.append("\\midrule")
    rows.append(
        f"SFP-Dense-INT8 (0-param) & {m_d8['mean_wire_kib']:.1f} & {_fmt_delta(m_d8['delta_map50'])} / {m_d8['operational_conf025']['micro_f1']*100:.1f}\\% & "
        f"{e_d8['mean_ms']:.1f} / {e_d8['mean_dyn_j']:.3f} & {s_d8['mean_lat_ms']:.1f} / {s_d8['mean_dyn_j_per_frame']:.2f} & "
        f"{e_d8['mean_dyn_j'] + s_d8['mean_dyn_j_per_frame']:.2f} & 0.0 & --- \\\\"
    )
    rows.append(
        f"\\textbf{{SFP-6bPC-zstd ($W{{=}}1$ / $W4\\,K{{=}}{k4_s_n}$)}} & \\textbf{{{m_6b['mean_wire_kib']:.1f}}} & "
        f"\\textbf{{{_fmt_delta(m_6b['delta_map50'])} / {m_6b['operational_conf025']['micro_f1']*100:.1f}\\%}} & "
        f"\\textbf{{{e_6b['mean_ms']:.1f} / {e_6b['mean_dyn_j']:.3f}}} & "
        f"\\textbf{{{s_6b['mean_lat_ms']:.1f} / {s_6b['mean_dyn_j_per_frame']:.2f} ({fs_srv:.2f})}} & "
        f"\\textbf{{{e_6b['mean_dyn_j'] + s_6b['mean_dyn_j_per_frame']:.2f} ({e_6b['mean_dyn_j'] + fs_srv:.2f})}} & \\textbf{{0.0}} & \\textbf{{{k4_s} / {k8_s}}} \\\\"
    )
    rows.append(
        f"SFP-4bPC-zstd (0-param, Min-B) & {m_4b['mean_wire_kib']:.1f} & {_fmt_delta(m_4b['delta_map50'])} / {m_4b['operational_conf025']['micro_f1']*100:.1f}\\% & "
        f"{e_4b['mean_ms']:.1f} / {e_4b['mean_dyn_j']:.3f} & {s_4b['mean_lat_ms']:.1f} / {s_4b['mean_dyn_j_per_frame']:.2f} & "
        f"{e_4b['mean_dyn_j'] + s_4b['mean_dyn_j_per_frame']:.2f} & 0.0 & --- \\\\"
    )
    return "\n".join(rows), []


def gen_multicam_v3() -> tuple[str, list[str]]:
    """tab_multicam_v3 -- R4.10 / Rule 2 Sustained 3x30 s Multi-Camera Concurrency (strictly decoupled from 15 s sweep; excludes truncated overloaded FPS/energy)."""
    dmc, idle_w, sources = _load_sustained_multicam()
    if not dmc or idle_w is None:
        return missing("tab:multicam", "b5_ubuntu_multicam_fine"), ["tab:multicam missing b5_ubuntu_multicam_fine.json"]
    rows = [provenance(s) for s in sources]
    order = [
        ("W4_Pcores", "full_jpeg", "$W{=}4$ P-cores: Full+JPEG~Q75 ($3\\times 30$~s, $35$~s pre-soak per $K$)"),
        ("W4_Pcores", "sfp_6bpc_zstd", "$W{=}4$ P-cores: \\textbf{SFP-6bPC-zstd} ($3\\times 30$~s, $35$~s pre-soak per $K$)"),
        ("W8_4P4E", "full_jpeg", "$W{=}8$ 4P+4E: Full+JPEG~Q75 ($3\\times 30$~s, $35$~s pre-soak per $K$)"),
        ("W8_4P4E", "sfp_6bpc_zstd", "$W{=}8$ 4P+4E: \\textbf{SFP-6bPC-zstd} ($3\\times 30$~s, $35$~s pre-soak per $K$)"),
    ]
    for g_idx, (prof, mode, hdr) in enumerate(order):
        if g_idx > 0:
            rows.append("\\midrule")
        rows.append(f"\\multicolumn{{10}}{{l}}{{\\emph{{{hdr}}}}} \\\\")
        kmax_n, wide_gap = _dynamic_kmax(dmc, prof, mode)
        grp = [r for r in dmc if r["profile"] == prof and r["mode"] == mode]
        for r in grp:
            k_val = int(r["K_cameras"])
            w_cnt = int(r["workers"])
            svc_ms = float(r["decode_dequant_mean_ms"]) + float(r["dnn_nms_mean_ms"])
            rho = (k_val * float(r["fps_per_cam"]) * svc_ms / 1000.0) / w_cnt
            is_pass = float(r["sla_500ms_drop_pct"]) == 0.0
            is_cap = (k_val == kmax_n and kmax_n > 0)
            trunc = _has_truncated_wall(r)
            k_lbl = f"{k_val}$^\\ddagger$" if (is_cap and wide_gap) else str(k_val)
            k_s = f"\\textbf{{{k_lbl}}}" if is_cap else k_lbl
            rho_s = f"\\textbf{{{rho:.3f}}}" if is_cap else f"{rho:.3f}"
            if trunc or not is_pass:
                fps_s = "---$^\\dagger$" if trunc else f"{r['achieved_fps']:.1f}"
                en_s = "---$^\\dagger$" if trunc else f"({r['dyn_j_per_frame']:.3f})"
            else:
                fps_s = f"\\textbf{{{r['achieved_fps']:.1f}}}" if is_cap else f"{r['achieved_fps']:.1f}"
                en_s = f"\\textbf{{{r['dyn_j_per_frame']:.3f} $\\pm$ {r['sd_dyn_j_per_frame']:.3f}}}" if is_cap else f"{r['dyn_j_per_frame']:.3f} $\\pm$ {r['sd_dyn_j_per_frame']:.3f}"
            qp95_s = f"{r['queue_delay_p95_ms']:,.1f}"
            p95_s = f"\\textbf{{{r['server_total_p95_ms']:,.1f}}}" if is_cap else f"{r['server_total_p95_ms']:,.1f}"
            drop_s = f"\\textbf{{{r['sla_500ms_drop_pct']:.1f}\\%}}" if is_cap else f"{r['sla_500ms_drop_pct']:.1f}\\%"
            cpu_s = f"{r['cpu_util_pct']:.1f}\\%"
            rows.append(
                f"{k_s} & {rho_s} & {fps_s} & {qp95_s} & {r['server_total_mean_ms']:,.1f} & {p95_s} & "
                f"{drop_s} & {cpu_s} & {en_s} & {r['total_rss_mb']:,.0f} \\\\"
            )
    return "\n".join(rows), []


def gen_matched_econ() -> tuple[str, list[str]]:
    """tab_matched_econ -- Matched-load vs. ceiling-consolidation server and combined compute energy (excluding radio TX)."""
    p_srv = REPO / "pi5_results" / "b5_ubuntu_single.json"
    p_en = REPO / "pi5_results_from_pi" / "b4_pi5_energy_stock.json"
    p_en_p = REPO / "pi5_results_from_pi" / "b4_pi5_energy_patch_stock.json"
    dmc, idle_w, mc_srcs = _load_sustained_multicam()
    if not (p_srv.exists() and p_en.exists() and p_en_p.exists() and dmc):
        return missing("tab:matched_econ", "sustained energy logs"), ["tab:matched_econ missing logs"]
    dsrv = json.loads(p_srv.read_text(encoding="utf-8"))
    den = json.loads(p_en.read_text(encoding="utf-8"))
    den_p = json.loads(p_en_p.read_text(encoding="utf-8"))

    e_j75 = float(den["jpeg_q75"]["mean_dyn_j"])
    e_sfp_stock = float(den["sfp_6bpc_zstd"]["mean_dyn_j"])
    e_sfp_patch = float(den_p["sfp_6bpc_zstd_anchor"]["mean_dyn_j"])

    def _cell(prof: str, mode: str, k: int) -> float:
        return float(next(r for r in dmc if r["profile"] == prof and r["mode"] == mode and int(r["K_cameras"]) == k)["dyn_j_per_frame"])

    specs = [
        ("Single-stream ($W{=}1$, 8 threads)", dsrv["yolov8n_full_jpeg_plus_nms"]["mean_dyn_j_per_frame"], dsrv["yolov8n_sfp_6bpc_zstd"]["mean_dyn_j_per_frame"]),
    ]
    for w,profile in [(4,'W4_Pcores'), (8,'W8_4P4E')]:
        sets=[{int(t['K_cameras']) for t in dmc if t['profile']==profile and t['mode']==m
               and not _has_truncated_wall(t) and float(t['sla_500ms_drop_pct'])==0}
              for m in ('full_jpeg','sfp_6bpc_zstd')]
        for k in sorted(sets[0] & sets[1]):
            specs.append(("Matched fleet ($W{=}"+str(w)+"$, both $K{=}"+str(k)+"$)",
                          _cell(profile,'full_jpeg',k),_cell(profile,'sfp_6bpc_zstd',k)))
        if w==4:
            kj,ks=map(max,sets)
            boundary=("\\textbf{Ceiling consolidation ($W{=}4$, $K{=}"+str(kj)+"$ vs.\\ $"+str(ks)+"$)}",
                      _cell(profile,'full_jpeg',kj),_cell(profile,'sfp_6bpc_zstd',ks))
    specs.append(boundary)
    rows = [provenance(p_srv), provenance(mc_srcs[0]), provenance(p_en), provenance(p_en_p)]
    for lbl, sj, ss in specs:
        srv_chg = (ss / sj - 1.0) * 100.0
        cj = sj + e_j75
        cs_st = ss + e_sfp_stock
        cs_pt = ss + e_sfp_patch
        d_st = (cs_st / cj - 1.0) * 100.0
        d_pt = (cs_pt / cj - 1.0) * 100.0
        rows.append(
            f"{lbl} & {sj:.3f} / {ss:.3f} & {srv_chg:+.1f}\\% & "
            f"{cj:.3f} / {cs_st:.3f} ({cs_pt:.3f}) & {d_st:+.1f}\\% ({d_pt:+.1f}\\%) \\\\"
        )
    return "\n".join(rows), []


def gen_hil_v3() -> tuple[str, list[str]]:
    """tab_hil_v3 -- R4.8/R4.11 Live Pi 5 <-> Ubuntu HIL bandwidth sweep (+20 ms netem), congested IoT, & matched LAN Plain vs TLS 1.3."""
    specs = [
        ("b4_pi5_hil_bw_1mbit.json", "1~Mbps (+20~ms UL \\texttt{netem})"),
        ("b4_pi5_hil_bw_5mbit.json", "5~Mbps (+20~ms UL \\texttt{netem})"),
        ("b4_pi5_hil_bw_10mbit.json", "10~Mbps (+20~ms UL \\texttt{netem})"),
        ("b4_pi5_hil_bw_30mbit.json", "30~Mbps (+20~ms UL \\texttt{netem})"),
        ("b4_pi5_hil_bw_100mbit.json", "100~Mbps (+20~ms UL \\texttt{netem})"),
        ("b4_pi5_hil_iot_1mbit_loss2.json", "Congested IoT (1~Mbps, +75~ms UL, 2\\% loss)"),
    ]
    rows = []
    for idx, (fn, lbl) in enumerate(specs):
        p = REPO / "pi5_results_from_pi" / fn
        if not p.exists():
            return missing("tab:hil_v3", fn), [f"tab:hil_v3 missing {fn}"]
        if idx == 5:
            rows.append("\\midrule")
        d = json.loads(p.read_text(encoding="utf-8"))["paths"]
        j = d["full_edge_json"]
        q = d["jpeg_q75"]
        s6 = d["sfp_6bpc_zstd"]
        sd = d["sfp_dense_int8"]
        rows.append(
            f"{lbl} & {j['tx_plus_srv_mean_ms']:,.1f} & "
            f"{q['tx_plus_srv_mean_ms']:,.1f} ({q['srv_mean_ms']:.1f}) & "
            f"\\textbf{{{s6['tx_plus_srv_mean_ms']:,.1f}}} ({s6['srv_mean_ms']:.1f}) & "
            f"{s6['tx_plus_srv_p95_ms']:,.1f} & {sd['tx_plus_srv_mean_ms']:,.1f} \\\\"
        )
    p_tc = REPO / "pi5_results_from_pi" / "b4_pi5_hil_tls_compare.json"
    rows.append("\\midrule")
    if p_tc.exists():
        tc = json.loads(p_tc.read_text(encoding="utf-8"))["summary"]
        tp = tc["paths"]
        hs = tc["tls_handshake_mean_ms"]
        rows.append(
            f"Unshaped LAN Plain TCP (matched) & {tp['full_edge_json']['plain_e2e_mean_ms']:,.1f} & "
            f"{tp['jpeg_q75']['plain_e2e_mean_ms']:,.1f} ({tp['jpeg_q75']['plain_srv_post_read_ms']:.1f}) & "
            f"\\textbf{{{tp['sfp_6bpc_zstd']['plain_e2e_mean_ms']:,.1f}}} ({tp['sfp_6bpc_zstd']['plain_srv_post_read_ms']:.1f}) & "
            f"{tp['sfp_6bpc_zstd']['plain_e2e_p95_ms']:,.1f} & {tp['sfp_dense_int8']['plain_e2e_mean_ms']:,.1f} \\\\"
        )
        rows.append(
            f"Unshaped LAN + \\textbf{{TLS~1.3}} ({hs:.1f}~ms HS) & {tp['full_edge_json']['tls13_e2e_mean_ms']:,.1f} & "
            f"{tp['jpeg_q75']['tls13_e2e_mean_ms']:,.1f} ({tp['jpeg_q75']['tls13_srv_post_read_ms']:.1f}) & "
            f"\\textbf{{{tp['sfp_6bpc_zstd']['tls13_e2e_mean_ms']:,.1f}}} ({tp['sfp_6bpc_zstd']['tls13_srv_post_read_ms']:.1f}) & "
            f"{tp['sfp_6bpc_zstd']['tls13_e2e_p95_ms']:,.1f} & {tp['sfp_dense_int8']['tls13_e2e_mean_ms']:,.1f} \\\\"
        )
    else:
        p_tls = REPO / "pi5_results_from_pi" / "b4_pi5_hil_lan_tls_tls13.json"
        if p_tls.exists():
            d = json.loads(p_tls.read_text(encoding="utf-8"))["paths"]
            j, q, s6, sd = d["full_edge_json"], d["jpeg_q75"], d["sfp_6bpc_zstd"], d["sfp_dense_int8"]
            rows.append(
                f"Unshaped LAN + \\textbf{{TLS~1.3}} (30.5~ms HS) & {j['tx_plus_srv_mean_ms']:,.1f} & "
                f"{q['tx_plus_srv_mean_ms']:,.1f} ({q['srv_mean_ms']:.1f}) & "
                f"\\textbf{{{s6['tx_plus_srv_mean_ms']:,.1f}}} ({s6['srv_mean_ms']:.1f}) & "
                f"{s6['tx_plus_srv_p95_ms']:,.1f} & {sd['tx_plus_srv_mean_ms']:,.1f} \\\\"
            )
    return "\n".join([f"% Source: pi5_results_from_pi/b4_pi5_hil_*.json (canonical 640x640 bus.jpg)", *rows]), []


def gen_blackout() -> tuple[str, list[str]]:
    """tab_blackout -- Rule 7 / R4.8 genuine kernel tc/netem 3.0 s intermittent connectivity blackout."""
    p = REPO / "pi5_results_from_pi" / "b4_pi5_blackout_netem_blackout.json"
    if not p.exists():
        return missing("tab:blackout", "b4_pi5_blackout_netem_blackout"), ["tab:blackout missing netem_blackout log"]
    d = json.loads(p.read_text(encoding="utf-8"))
    f, l = d["fifo_bufferbloat"], d["lifo_fresh"]
    rows = [
        provenance(p),
        f"Deep FIFO ($Q_{{\\max}}{{=}}128$) & {f['frames_delivered']} / {f['frames_dropped_stale']} / {f['frames_pending_at_end']} & "
        f"{f['age_mean_ms']:,.1f} & {f['age_p95_ms']:,.1f} & {f['age_max_ms']:,.1f} & {f['post_blackout_last10_mean_ms']:,.1f} \\\\",
        f"\\textbf{{Latest-Frame ($Q_{{\\max}}{{=}}1$)}} & \\textbf{{{l['frames_delivered']} / {l['frames_dropped_stale']} / {l['frames_pending_at_end']}}} & "
        f"\\textbf{{{l['age_mean_ms']:,.1f}}} & \\textbf{{{l['age_p95_ms']:,.1f}}} & \\textbf{{{l['age_max_ms']:,.1f}}} & \\textbf{{{l['post_blackout_last10_mean_ms']:,.1f}}} \\\\",
    ]
    return "\n".join(rows), []


def gen_multibudget_screen() -> tuple[str, list[str]]:
    """tab_multibudget_screen -- Retrospective multi-budget screening across 6 payload limits on 50 blind OOD backbones."""
    p = REPO / "pi5_results" / "b6_zero_hardware_summary.json"
    if not p.exists():
        return missing("tab:multibudget", "b6_zero_hardware_summary"), ["tab:multibudget missing summary"]
    d = json.loads(p.read_text(encoding="utf-8"))
    scr = d["multibudget_screen"]
    by_b: dict[int, dict[str, dict]] = {}
    for r in scr:
        by_b.setdefault(int(r["KiB"]), {})[r["feature"]] = r
    rows = [provenance(p)]
    tot_all = {"params_M": 0, "stride8_c8": 0, "stride8_c8_plus_gamma": 0}
    tot_nt = {"params_M": 0, "stride8_c8": 0, "stride8_c8_plus_gamma": 0}
    for b in sorted(by_b):
        g = by_b[b]
        n_fit = int(g["params_M"]["TP"]) + int(g["params_M"]["FN"])
        cells = []
        for feat in ("params_M", "stride8_c8", "stride8_c8_plus_gamma"):
            fp, fn = int(g[feat]["FP"]), int(g[feat]["FN"])
            tot_all[feat] += fp + fn
            if b >= 768:
                tot_nt[feat] += fp + fn
            cells.append(f"{fp} / {fn}")
        rows.append(f"{b:,} & {n_fit} / 50 & {cells[0]} & {cells[1]} & \\textbf{{{cells[2]}}} \\\\")
    rows.append("\\midrule")
    rows.append(
        f"Non-trivial 768--2{{,}}048 (200 dec.) & --- & "
        f"{tot_nt['params_M']} ({(1-tot_nt['params_M']/200)*100:.1f}\\%) & "
        f"{tot_nt['stride8_c8']} ({(1-tot_nt['stride8_c8']/200)*100:.1f}\\%) & "
        f"\\textbf{{{tot_nt['stride8_c8_plus_gamma']} ({(1-tot_nt['stride8_c8_plus_gamma']/200)*100:.1f}\\%)}} \\\\"
    )
    rows.append(
        f"\\textbf{{All 6 budgets (300 dec.)}} & --- & "
        f"{tot_all['params_M']} ({(1-tot_all['params_M']/300)*100:.1f}\\%) & "
        f"{tot_all['stride8_c8']} ({(1-tot_all['stride8_c8']/300)*100:.1f}\\%) & "
        f"\\textbf{{{tot_all['stride8_c8_plus_gamma']} ({(1-tot_all['stride8_c8_plus_gamma']/300)*100:.1f}\\%)}} \\\\"
    )
    return "\n".join(rows), []


def gen_paired_bootstrap() -> tuple[str, list[str]]:
    """tab_paired_bootstrap -- 2,000-draw paired COCO val2017 (N=5,000) YOLOv8n bootstrap 95% CIs."""
    p = REPO / "pi5_results" / "b3_paired_bootstrap_yolov8n.json"
    if not p.exists():
        return missing("tab:paired_boot", "b3_paired_bootstrap_yolov8n"), ["tab:paired_boot missing JSON"]
    d = json.loads(p.read_text(encoding="utf-8"))
    by_cm = {(r["contrast"], r["metric"]): r for r in MATCHED["COCO_intervals"]}
    rows = [provenance(p), provenance(MATCHED_PATH)]
    ap_specs = [
        ("AP50", "COCO $\\text{AP}_{50}$ (pp)"),
        ("AP50_95", "COCO $\\text{AP}_{50\\text{:}95}$ (pp)"),
        ("AP_small", "Small $\\text{AP}_S$ (pp)"),
        ("AP_medium", "Medium $\\text{AP}_M$ (pp)"),
        ("AP_large", "Large $\\text{AP}_L$ (pp)"),
    ]
    def _fmt_ci(r: dict, dec: int = 3) -> str:
        return f"${r['observed']:+.{dec}f}$ [$ {r['lower']:+.{dec}f},\\, {r['upper']:+.{dec}f} $]"

    for mk, mlbl in ap_specs:
        c1 = _fmt_ci(by_cm[("sfp-base", mk)])
        c2 = _fmt_ci(by_cm[("ae-base", mk)])
        c3 = _fmt_ci(by_cm[("sfp-ae", mk)])
        rows.append(f"{mlbl} & {c1} & {c2} & \\textbf{{{c3}}} \\\\")
    rows.append("\\midrule")
    f_sfp = by_cm[("sfp_vs_FP32", "micro_F1")]
    f_ae = by_cm[("ae_vs_FP32", "micro_F1")]
    f_diff = by_cm[("sfp-ae", "micro_F1")]
    rows.append(
        f"Operational Micro $F_1$ (vs.\\ FP32) & "
        f"${f_sfp['observed']:.4f}$ [${f_sfp['lower']:.4f},\\, {f_sfp['upper']:.4f}$] & "
        f"${f_ae['observed']:.4f}$ [${f_ae['lower']:.4f},\\, {f_ae['upper']:.4f}$] & "
        f"\\textbf{{${f_diff['observed']:+.4f}$ [${f_diff['lower']:+.4f},\\, {f_diff['upper']:+.4f}$]}} \\\\"
    )
    return "\n".join(rows), []


def gen_audit_v2() -> tuple[str, list[str]]:
    """tab_audit_v2 -- B1 family-decorrelated CV & blind OOD-50 audit table (R4.1)."""
    p = REPO / "pi5_results" / "audit_v2_results.json"
    if not p.exists():
        return missing("tab:audit_cv", "audit_split_feasibility_v2"), []
    d = json.loads(p.read_text(encoding="utf-8"))
    cv = d["orig_93_cv"]
    ood = d["blind_ood_50"]
    rows = [provenance(p)]
    specs = [
        ("Parameters ($P$)", cv["params_M"], ood["params_M"]),
        ("Compute (GFLOPs@640)", cv["gflops_640"], None),
        ("\\textbf{Stride-8 Width ($C_8$)}", cv["stride8_c8"], ood["stride8_c8"]),
    ]
    for lbl, c, o in specs:
        ci = c["cluster_bootstrap_r2_ci95"]
        o_r2 = f"{o['r2_log10']:.3f}" if o else "---"
        o_acc = f"{o['budget_1mb_acc']*100:.1f}\\%" if o else "---"
        rows.append(
            f"{lbl} & {c['insample']['r2_log10']:.3f} & [{ci[0]:.2f},\\,{ci[1]:.2f}] & "
            f"{c['one_per_family_1000draws']['r2_mean']:.3f} & {c['lofo_cv']['r2_log10']:.3f} & "
            f"{c['group_kfold_5']['r2_log10']:.3f} & {o_r2} & {o_acc} \\\\"
        )
    o2 = ood["stride8_c8_plus_gamma"]
    rows.append(
        f"$C_8 + \\gamma$ (2-scalar) & --- & --- & --- & --- & --- & "
        f"{o2['r2_log10']:.3f} & {o2['budget_1mb_acc']*100:.1f}\\% \\\\"
    )
    return "\n".join(rows), []


def gen_b0_geometry() -> tuple[str, list[str]]:
    """tab_b0_geometry -- Programmatic model graph, param split & SFP2 wire geometry (B0)."""
    p = REPO / "pi5_results" / "b0_model_geometry.json"
    if not p.exists():
        return missing("tab:b0_geometry", "b0_verify_models"), []
    data = json.loads(p.read_text(encoding="utf-8"))
    rows = [provenance(p)]
    for m in data.get("models", []):
        p_edge = m["edge_params"] / 1e6
        p_srv = m["server_params"] / 1e6
        for mkey in ("canonical_640", "native_512", "controlled_640", "native_transform", "controlled_640_square"):
            if mkey not in m:
                continue
            md = m[mkey]
            if md.get("status") == "error":
                continue
            rows.append(
                f"{m['name']} ({mkey.replace('_', ' ')}) & "
                f"{p_edge:.2f}M / {p_srv:.2f}M & "
                f"{md['sfp_dense_int8_wire_kib']:.1f} & "
                f"{md['sfp_6bpc_zstd_wire_kib']:.1f} & "
                f"{md['sfp_6bpc_pack_wire_kib']:.1f} \\\\"
            )
    return "\n".join(rows), []


def gen_privacy_v3() -> tuple[str, list[str]]:
    """tab:privacy_v3 -- 3-attack feature inversion & scale-stratified FaceNet audit (b6_privacy_audit.json)."""
    p = REPO / "pi5_results" / "b6_privacy_audit.json"
    if not p.exists():
        return missing("tab:privacy_v3", "b6_privacy_audit"), []
    d = json.loads(p.read_text(encoding="utf-8"))
    rows = [provenance(p)]
    atk_names = [
        ("atk1_l1", "Attack 1: L1 U-Net"),
        ("atk2_vgg_ssim", "Attack 2: VGG+SSIM ResUNet"),
        ("atk3_wb_tv", "Attack 3: White-Box Box-TV"),
    ]
    reg_names = [
        ("fp32", "FP32"),
        ("dense_int8", "SFP-Dense-INT8"),
        ("6bpc", "SFP-6bPC"),
    ]

    def _fmt_cos(v):
        return f"{v:.3f}" if v is not None else "---"

    # COCO val2017 (n=200, 68 MTCNN faces): show all 3 attacks on SFP-6bPC + Attack 3 across FP32 & Dense-INT8
    coco = d["coco_val2017"]
    rows.append("\\multicolumn{7}{l}{\\emph{Panel A: Held-out \\texttt{COCO val2017} ($n{=}200$, $68$ MTCNN faces, VGGFace2 cosine)}} \\\\")
    for rkey, rlbl in reg_names:
        for akey, albl in atk_names:
            # Show all 3 attacks for SFP-6bPC; show Attack 2 & Attack 3 for FP32 & Dense-INT8 to prove near-invariance
            if rkey != "6bpc" and akey == "atk1_l1":
                continue
            m = coco[rkey][akey]
            bold = (rkey == "6bpc" and akey == "atk3_wb_tv")
            cos_str = f"{_fmt_cos(m['face_cos_large_gt64'])} / {_fmt_cos(m['face_cos_med_32_64'])} / {_fmt_cos(m['face_cos_small_lt32'])}"
            if bold:
                rows.append(
                    f"\\textbf{{{albl} ({rlbl})}} & \\textbf{{{m['psnr_db']:.2f}}} & \\textbf{{{m['ssim']:.3f}}} & "
                    f"\\textbf{{{m['vgg_perceptual_l1']:.3f}}} & \\textbf{{{m['yolov8m_object_f1_pct']:.1f}\\%}} & "
                    f"\\textbf{{{m['face_detect_recovery_pct']:.1f}\\%}} & \\textbf{{{cos_str}}} \\\\"
                )
            else:
                rows.append(
                    f"{albl} ({rlbl}) & {m['psnr_db']:.2f} & {m['ssim']:.3f} & "
                    f"{m['vgg_perceptual_l1']:.3f} & {m['yolov8m_object_f1_pct']:.1f}\\% & "
                    f"{m['face_detect_recovery_pct']:.1f}\\% & {cos_str} \\\\"
                )

    vd = d.get("visdrone_test_dev", {})
    if "6bpc" in vd:
        rows.append("\\midrule")
        rows.append("\\multicolumn{7}{l}{\\emph{Panel B: Blind aerial \\texttt{VisDrone-test-dev} ($n{=}100$, only $4$ raw faces detected)}} \\\\")
        for akey, albl in atk_names:
            m = vd["6bpc"][akey]
            rows.append(
                f"{albl} (SFP-6bPC) & {m['psnr_db']:.2f} & {m['ssim']:.3f} & "
                f"{m['vgg_perceptual_l1']:.3f} & {m['yolov8m_object_f1_pct']:.1f}\\% & "
                f"{m['face_detect_recovery_pct']:.1f}\\% & --- \\\\"
            )
    return "\n".join(rows), []


def gen_privacy_ocr() -> tuple[str, list[str]]:
    """tab:privacy_ocr -- Non-biometric RapidOCR license-plate recoverability under White-Box TV (b6_privacy_audit.json)."""
    p = REPO / "pi5_results" / "b6_privacy_audit.json"
    if not p.exists():
        return missing("tab:privacy_ocr", "b6_privacy_audit"), []
    d = json.loads(p.read_text(encoding="utf-8"))
    scales = d["ocr_plate_probe"]["scales"]
    rows = [provenance(p)]
    meta = [
        ("small_14px", "Small distant ($\\approx 14$~px char, $1.8\\times$ stride-8)"),
        ("medium_26px", "Medium ($\\approx 26$~px char, $3.3\\times$ stride-8)"),
        ("large_46px", "Close-up large ($\\approx 46$~px char, $5.8\\times$ stride-8)"),
    ]
    for skey, slbl in meta:
        s = scales[skey]
        r6 = s["6bpc"]
        rf = s["fp32"]
        ri = s["dense_int8"]
        rows.append(
            f"{slbl} & {r6['exact_plate_match_orig']} & "
            f"{rf['exact_plate_match_wb_tv']} ({rf['char_recovery_or_ncc']*100:.1f}\\%) & "
            f"{ri['exact_plate_match_wb_tv']} ({ri['char_recovery_or_ncc']*100:.1f}\\%) & "
            f"\\textbf{{{r6['exact_plate_match_wb_tv']} ({r6['char_recovery_or_ncc']*100:.1f}\\%)}} \\\\"
        )
    return "\n".join(rows), []


def gen_privacy_pareto() -> tuple[str, list[str]]:
    """tab:privacy_pareto -- Zero-parameter privacy-utility Pareto frontier (b6_privacy_pareto.json + b6_privacy_extend.json)."""
    p = REPO / "pi5_results" / "b6_privacy_pareto.json"
    if not p.exists():
        return missing("tab:privacy_pareto", "b6_privacy_pareto"), []
    d = json.loads(p.read_text(encoding="utf-8"))
    u_map = d["utility_n500"]["regimes"]
    p_map = d["privacy_coco_n200"]
    o_map = d["ocr_plate_probe"]
    order = [
        ("6bpc_clean", "\\texttt{SFP-6bPC} (clean anchor)"),
        ("4bpc_clean", "\\texttt{SFP-4bPC} ($191.2$~KiB)"),
        ("6bpc_l4_snr20", "\\texttt{SFP-6bPC} + L4 AWGN ($20$~dB)"),
        ("6bpc_l4_snr15", "\\texttt{SFP-6bPC} + L4 AWGN ($15$~dB)"),
        ("6bpc_l4_snr10", "\\texttt{SFP-6bPC} + L4 AWGN ($10$~dB)"),
        ("6bpc_l4_snr5", "\\texttt{SFP-6bPC} + L4 AWGN ($5$~dB)"),
    ]
    rows = [provenance(p)]
    for key, lbl in order:
        u = u_map[key]
        a2 = p_map[key]["atk2_vgg_ssim"]
        a3 = p_map[key]["atk3_masked_wb_tv"]
        o46 = o_map[key]["large_46px"]
        rows.append(
            f"{lbl} & {u['map50']:.4f} ({_fmt_delta(u['delta_map50'])}) & "
            f"{u['ap_s']:.4f} ({_fmt_delta(u['delta_ap_s'])}) & {u['micro_f1_pct']:.1f}\\% & "
            f"{a3['psnr_db']:.2f} / {a3['ssim']:.3f} & "
            f"{a2['face_cos_large_gt64']:.3f} / {a3['face_cos_large_gt64']:.3f} & "
            f"{o46['exact_match']} ({o46['char_recovery_pct']:.1f}\\%) \\\\"
        )
    p_ext = REPO / "pi5_results" / "b6_privacy_extend.json"
    if p_ext.exists():
        ext = json.loads(p_ext.read_text(encoding="utf-8"))
        rows.append("\\midrule")
        for ek, lbl in (
            ("all_pyr_snr5", "\\texttt{SFP-6bPC} + All-Pyr AWGN ($5$~dB)"),
            ("all_pyr_snr0", "\\texttt{SFP-6bPC} + All-Pyr AWGN ($0$~dB)"),
        ):
            u = ext["utility_n500"]["regimes"][ek]
            pr = ext["privacy_coco_n200"][ek]
            o46 = ext["ocr_plate_probe"][ek]["large_46px"]
            rows.append(
                f"{lbl} & {u['map50']:.4f} ({_fmt_delta(u['delta_map50'])}) & "
                f"{u['ap_s']:.4f} ({_fmt_delta(u['delta_ap_s'])}) & {u['micro_f1_pct']:.1f}\\% & "
                f"{pr['atk3_psnr_db']:.2f} / {pr['atk3_ssim']:.3f} & "
                f"{pr['atk2_face_cos_large']:.3f} / {pr['atk3_face_cos_large']:.3f} & "
                f"{o46['exact_match']} ({o46['char_recovery_pct']:.1f}\\%) \\\\"
            )
    return "\n".join(rows), []


TABLES = {
    "tab_b0_geometry": gen_b0_geometry,
    "tab_audit_v2": gen_audit_v2,
    "tab_entropy_v3": gen_entropy_v3,
    "tab_multiarch_e2e": gen_multiarch_e2e,
    "tab_quant_v3": gen_quant_v3,
    "tab_perclass_v3": gen_perclass_v3,
    "tab_jpeg": gen_jpeg,
    "tab_ablation": gen_ablation,
    "tab_packetloss": gen_packetloss,
    "tab_sweep": gen_sweep,
    "tab_ordering": gen_ordering,
    "tab_int8": gen_int8,
    "tab_throttle_models": gen_throttle_and_models,
    "tab_multiimage": gen_multiimage,
    "validation_visdrone": gen_visdrone,
    "tab_visdrone_classes": gen_visdrone_classes,
    "tab_map": gen_map,
    "tab_sensitivity_v3": gen_sensitivity_v3,
    "tab_autoencoder": gen_autoencoder,
    "tab_computetax": gen_computetax,
    "tab_energy": gen_energy,
    "tab_five_constraint": gen_five_constraint_hw,
    "tab_master_econ": gen_master_econ,
    "tab_matched_econ": gen_matched_econ,
    "tab_multicam_v3": gen_multicam_v3,
    "tab_hil_v3": gen_hil_v3,
    "tab_blackout": gen_blackout,
    "tab_multibudget_screen": gen_multibudget_screen,
    "tab_paired_bootstrap": gen_paired_bootstrap,
    "tab_privacy_v3": gen_privacy_v3,
    "tab_privacy_ocr": gen_privacy_ocr,
    "tab_privacy_pareto": gen_privacy_pareto,
}



if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, build in TABLES.items():
        body, issues = build()
        if issues or "MISSING" in body.upper():
            raise ValueError((name, issues, body[:150]))
        (OUT_DIR / (name + ".tex")).write_text(body + "\n", encoding="utf8")
    import hashlib
    expected = json.loads((REPO / "table_hashes.json").read_bytes())
    assert len(expected) == len(TABLES)
    for name, digest in expected.items():
        lines = (OUT_DIR / name).read_text(encoding="utf8").splitlines()
        payload = "\n".join(l.rstrip() for l in lines if l.strip() and not l.startswith("%")).encode()
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError(f"Different table body in {name}")
    print(len(TABLES), "table bodies match the archived data rows")
