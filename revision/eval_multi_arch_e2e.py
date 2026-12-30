#!/usr/bin/env python3
"""
eval_multi_arch_e2e.py — Full 5,000-Image COCO val2017 Multi-Family E2E Benchmark (B2 / R4.3, R4.4, R4.5)
========================================================================================================
Evaluates lightweight FPN/BiFPN detectors across 3 distinct architectural families (+ 2 heavy R50 controls)
using eval_core.py (Rule-3 range-expanded nudged quant, ZERO oracle mask, Rule-4 SFP2 binary wire):

  Lightweight FPN/BiFPN Core Matrix (R4.3):
    - yolov8n      : YOLOv8n (CSPDarknet-C2f + PAN, cut [4,6,9]) + full low-bit frontier for tab:quant
    - yolov5nu     : YOLOv5nu (CSPDarknet-C3 + PAN, cut [4,6,10] pre-Upsample; also yolov5nu_sppf [4,6,9])
    - yolo11n      : YOLO11n (C3k2+C2PSA + PAN, cut [4,6,10])
    - effdet_d0_512: EfficientDet-D0 (EfficientNet-B0 + BiFPN, native 512x512)
    - effdet_d0_640: EfficientDet-D0 (EfficientNet-B0 + BiFPN, controlled 640x640)
    - mnv3_fpn_800 : Faster R-CNN-MobileNetV3-Large-FPN (native min_size=800; Edge 2.95M / Server 16.44M)
    - mnv3_fpn_640 : Faster R-CNN-MobileNetV3-Large-FPN (controlled 640x640)
    - mnv3_320     : Faster R-CNN-MobileNetV3-Large-320-FPN (native min_size=320)

  Heavy Cross-Family Controls:
    - retinanet_r50 : RetinaNet-ResNet50-FPN (3-level C3-C5, ReLU)
    - fasterrcnn_r50: Faster R-CNN-ResNet50-FPN (4-level C2-C5, ReLU)

Metrics per (detector, compression config):
  - Official pycocotools COCOeval GT: mAP@50, mAP@50:95, mAP@75, AP_S, AP_M, AP_L,
    all 80 per-class APs + 6 surveillance classes + 5 worst-delta classes out of 80 (R4.4).
  - Operational (conf >= 0.25) self-referential metrics over all N images:
    TP, Surplus FP, Missed FN, Micro Precision/Recall/F1, Fidelity F & Symmetric F_sym
    (mean, 95% CI, median, >=90% frac), Mean Matched IoU, Mean Conf Delta.
  - Agreement-mAP (on stratified 500-image subset, baseline detections as GT).
  - Real SFP2 wire KiB (mean +/- SD over 500 stratified images, including exact header+meta).

Saves each detector immediately to pi5_results/e2e_coco_<key>.json (resumable).
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import torch
import torchvision.models.detection as tv_det
from ultralytics import YOLO

import eval_core as ec

REPO = Path(__file__).resolve().parent
COCO_VAL_DIR = REPO / "datasets" / "coco" / "images" / "val2017"
COCO_VAL_ANN = REPO / "datasets" / "coco" / "annotations" / "instances_val2017.json"
OUT_DIR = REPO / "pi5_results"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SURVEILLANCE_CLASSES = ["person", "bicycle", "car", "motorcycle", "bus", "truck"]


def _load_coco_index(limit: int | None = None) -> tuple[COCO, list[dict[str, Any]], list[int]]:
    gt = COCO(str(COCO_VAL_ANN))
    imgs = sorted(gt.dataset["images"], key=lambda x: x["id"])
    if limit is not None:
        imgs = imgs[:limit]
    cat_ids = sorted(gt.getCatIds())
    return gt, imgs, cat_ids


def _append_coco_preds(
    out_chunks: list[np.ndarray],
    img_id: int,
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    cat_ids_arr: np.ndarray,
) -> None:
    """Append vectorized [N, 7] float32 rows: [image_id, x1, y1, w, h, score, category_id]."""
    if len(boxes_xyxy) == 0:
        return
    w = boxes_xyxy[:, 2] - boxes_xyxy[:, 0]
    h = boxes_xyxy[:, 3] - boxes_xyxy[:, 1]
    valid = (w > 0.0) & (h > 0.0)
    if not np.any(valid):
        return
    n = int(valid.sum())
    arr = np.empty((n, 7), dtype=np.float32)
    arr[:, 0] = float(img_id)
    arr[:, 1] = boxes_xyxy[valid, 0]
    arr[:, 2] = boxes_xyxy[valid, 1]
    arr[:, 3] = w[valid]
    arr[:, 4] = h[valid]
    arr[:, 5] = scores[valid]
    arr[:, 6] = cat_ids_arr[valid]
    out_chunks.append(arr)


def _stack_chunks(chunks: list[np.ndarray]) -> np.ndarray:
    if not chunks:
        return np.empty((0, 7), dtype=np.float32)
    return np.vstack(chunks)


def _compute_agreement_map(
    base_chunks_500: list[np.ndarray],
    comp_chunks_500: list[np.ndarray],
    img_ids_500: list[int],
) -> dict[str, float]:
    b_arr = _stack_chunks(base_chunks_500)
    c_arr = _stack_chunks(comp_chunks_500)
    if len(b_arr) == 0 or len(c_arr) == 0:
        return {"agreement_map50": 0.0, "agreement_map5095": 0.0}
    gt_syn = COCO()
    cats = sorted({int(x) for x in b_arr[:, 6]} | {int(x) for x in c_arr[:, 6]})
    anns = []
    for aid in range(len(b_arr)):
        w, h = float(b_arr[aid, 3]), float(b_arr[aid, 4])
        anns.append({
            "id": aid + 1,
            "image_id": int(b_arr[aid, 0]),
            "category_id": int(b_arr[aid, 6]),
            "bbox": [float(b_arr[aid, 1]), float(b_arr[aid, 2]), w, h],
            "area": max(1.0, w * h),
            "iscrowd": 0,
        })
    gt_syn.dataset = {
        "images": [{"id": iid} for iid in sorted(set(img_ids_500))],
        "annotations": anns,
        "categories": [{"id": c} for c in cats],
    }
    gt_syn.createIndex()
    dt_syn = gt_syn.loadRes(c_arr)
    ev = COCOeval(gt_syn, dt_syn, "bbox")
    ev.params.imgIds = sorted(set(img_ids_500))
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    res = {
        "agreement_map50": round(float(ev.stats[1]), 4),
        "agreement_map5095": round(float(ev.stats[0]), 4),
    }
    del gt_syn, dt_syn, ev, b_arr, c_arr
    gc.collect()
    return res


def _eval_coco_gt_obj(gt: COCO, pred_chunks: list[np.ndarray], img_ids: list[int]) -> dict[str, Any]:
    arr = _stack_chunks(pred_chunks)
    if len(arr) == 0:
        return {"map5095": 0.0, "map50": 0.0, "map75": 0.0, "ap_s": 0.0, "ap_m": 0.0, "ap_l": 0.0, "per_class": {}}
    dt = gt.loadRes(arr)
    ev = COCOeval(gt, dt, "bbox")
    ev.params.imgIds = sorted(set(img_ids))
    ev.evaluate()
    ev.accumulate()
    ev.summarize()

    prec = ev.eval["precision"]  # (T, R, K, A, M)
    cat_ids = ev.params.catIds
    cats = {c["id"]: c["name"] for c in gt.loadCats(cat_ids)}
    cls_map: dict[str, dict[str, float]] = {}
    for k_idx, cid in enumerate(cat_ids):
        p5095 = prec[:, :, k_idx, 0, 2]
        p50 = prec[0, :, k_idx, 0, 2]
        v5095 = float(np.mean(p5095[p5095 > -1])) if np.any(p5095 > -1) else float("nan")
        v50 = float(np.mean(p50[p50 > -1])) if np.any(p50 > -1) else float("nan")
        cls_map[cats[cid]] = {"category_id": int(cid), "map50": round(v50, 4), "map5095": round(v5095, 4)}

    out = {
        "map5095": round(float(ev.stats[0]), 4),
        "map50": round(float(ev.stats[1]), 4),
        "map75": round(float(ev.stats[2]), 4),
        "ap_s": round(float(ev.stats[3]), 4),
        "ap_m": round(float(ev.stats[4]), 4),
        "ap_l": round(float(ev.stats[5]), 4),
        "per_class": cls_map,
    }
    del arr, dt, ev
    pred_chunks.clear()
    gc.collect()
    return out


def _summarize_class_deltas(base_cls: dict[str, dict], comp_cls: dict[str, dict]) -> dict[str, Any]:
    surv = {}
    all_deltas = []
    for cname, bval in base_cls.items():
        cval = comp_cls.get(cname, {})
        b50, c50 = bval.get("map50", float("nan")), cval.get("map50", float("nan"))
        b95, c95 = bval.get("map5095", float("nan")), cval.get("map5095", float("nan"))
        if np.isnan(b50) or np.isnan(c50):
            continue
        d50 = round(c50 - b50, 4)
        d95 = round(c95 - b95, 4)
        rec = {"class": cname, "base_map50": b50, "comp_map50": c50, "delta_map50": d50,
               "base_map5095": b95, "comp_map5095": c95, "delta_map5095": d95}
        if cname in SURVEILLANCE_CLASSES:
            surv[cname] = rec
        all_deltas.append(rec)
    worst5 = sorted(all_deltas, key=lambda r: r["delta_map50"])[:5]
    return {"surveillance_6": surv, "worst_5_of_80_by_map50_delta": worst5}


def _compress_map_by_mode(
    bb: dict[int, torch.Tensor],
    mode_spec: dict[str, Any],
) -> dict[int, dict[str, Any]]:
    bits = mode_spec["bits"]
    pc = mode_spec["per_channel"]
    tau = mode_spec["tau"]
    apct = mode_spec.get("adaptive_pct")
    if isinstance(bits, dict):
        # Mixed precision mapped by sorted layer order (e.g. finest->4, mid->6, deepest->8)
        sorted_lids = sorted(bb.keys())
        return {
            lid: ec.compress_sfp_tensor(bb[lid], tau=tau, bits=bits[idx], per_channel=pc, adaptive_pct=apct)
            for idx, lid in enumerate(sorted_lids)
        }
    return {
        lid: ec.compress_sfp_tensor(t, tau=tau, bits=bits, per_channel=pc, adaptive_pct=apct)
        for lid, t in bb.items()
    }


def _standard_modes(include_lowbit_sweep: bool = False) -> list[dict[str, Any]]:
    modes = [
        {"key": "sfp_dense_int8", "label": "SFP-Dense-INT8 (tau=0.05)", "bits": 8, "per_channel": False, "tau": 0.05, "adaptive_pct": None, "codec": "none", "bitpack": False},
        {"key": "sfp_6bpc_zstd", "label": "SFP-6bPC-zstd (tau=0.05)", "bits": 6, "per_channel": True, "tau": 0.05, "adaptive_pct": None, "codec": "zstd", "bitpack": False},
        {"key": "sfp_6bpc_p7", "label": "SFP-6bPC-zstd (adaptive P7)", "bits": 6, "per_channel": True, "tau": 0.0, "adaptive_pct": 7.0, "codec": "zstd", "bitpack": False},
    ]
    if include_lowbit_sweep:
        modes.extend([
            {"key": "sfp_mixed_864", "label": "Mixed 8/6/4 PC (L9/L6/L4)", "bits": {0: 4, 1: 6, 2: 8}, "per_channel": True, "tau": 0.05, "adaptive_pct": None, "codec": "zstd", "bitpack": False},
            {"key": "sfp_4bpc_zstd", "label": "SFP-4bPC-zstd (tau=0.05)", "bits": 4, "per_channel": True, "tau": 0.05, "adaptive_pct": None, "codec": "zstd", "bitpack": False},
            {"key": "sfp_4bpt_zstd", "label": "SFP-4bPT-zstd (cautionary)", "bits": 4, "per_channel": False, "tau": 0.05, "adaptive_pct": None, "codec": "zstd", "bitpack": False},
        ])
    return modes


def _slice_op(boxes: np.ndarray, scores: np.ndarray, cls_arr: np.ndarray, conf: float = 0.25):
    if len(scores) == 0:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )
    keep = scores >= conf
    return boxes[keep], scores[keep], cls_arr[keep]


def _finalize_detector_result(
    det_key: str,
    meta_info: dict[str, Any],
    gt: COCO,
    img_ids: list[int],
    img_ids_500: list[int],
    base_coco_preds: list[dict[str, Any]],
    base_agr_preds: list[dict[str, Any]],
    modes: list[dict[str, Any]],
    mode_coco_preds: dict[str, list[dict[str, Any]]],
    mode_agr_preds: dict[str, list[dict[str, Any]]],
    mode_op_rows: dict[str, list[dict[str, Any]]],
    mode_wire_kib: dict[str, list[float]],
    mode_spars: dict[str, list[float]],
    elapsed_s: float,
) -> dict[str, Any]:
    print(f"  [{det_key}] Computing official pycocotools COCOeval on N={len(img_ids)} images...")
    base_gt = _eval_coco_gt_obj(gt, base_coco_preds, img_ids)
    print(
        f"    BASELINE FP32 -> mAP@50={base_gt['map50']:.4f} | mAP@50:95={base_gt['map5095']:.4f} | "
        f"AP_S={base_gt['ap_s']:.4f} | AP_M={base_gt['ap_m']:.4f} | AP_L={base_gt['ap_l']:.4f}"
    )

    mode_results = {}
    for ms in modes:
        mk = ms["key"]
        comp_gt = _eval_coco_gt_obj(gt, mode_coco_preds[mk], img_ids)
        agr = _compute_agreement_map(base_agr_preds, mode_agr_preds[mk], img_ids_500)
        op_agg = ec.aggregate_detection_metrics(mode_op_rows[mk])
        cls_summary = _summarize_class_deltas(base_gt["per_class"], comp_gt["per_class"])
        w_arr = np.array(mode_wire_kib[mk], dtype=np.float64) if mode_wire_kib[mk] else np.array([0.0])
        sp_arr = np.array(mode_spars[mk], dtype=np.float64) if mode_spars[mk] else np.array([0.0])

        mode_results[mk] = {
            "label": ms["label"],
            "mean_wire_kib": round(float(w_arr.mean()), 2),
            "std_wire_kib": round(float(w_arr.std(ddof=1)) if w_arr.size > 1 else 0.0, 2),
            "mean_sparsity_pct": round(float(sp_arr.mean() * 100.0), 2),
            "coco_gt": {k: v for k, v in comp_gt.items() if k != "per_class"},
            "delta_map50": round(comp_gt["map50"] - base_gt["map50"], 4),
            "delta_map5095": round(comp_gt["map5095"] - base_gt["map5095"], 4),
            "delta_ap_s": round(comp_gt["ap_s"] - base_gt["ap_s"], 4),
            "delta_ap_m": round(comp_gt["ap_m"] - base_gt["ap_m"], 4),
            "delta_ap_l": round(comp_gt["ap_l"] - base_gt["ap_l"], 4),
            "agreement_map_n500": agr,
            "operational_conf025": op_agg,
            "class_breakdown": cls_summary,
            "all_80_classes": comp_gt["per_class"],
        }
        print(
            f"    {mk:<16s} | wire={mode_results[mk]['mean_wire_kib']:6.1f} KiB | "
            f"mAP50={comp_gt['map50']:.4f} ({mode_results[mk]['delta_map50']:+.4f}) | "
            f"mAP50:95={comp_gt['map5095']:.4f} ({mode_results[mk]['delta_map5095']:+.4f}) | "
            f"F1={op_agg['micro_f1']*100:.2f}% | F_sym={op_agg['fidelity_sym']['mean']*100:.2f}%"
        )

    payload = {
        "detector_key": det_key,
        **meta_info,
        "n_images": len(img_ids),
        "device": DEVICE,
        "elapsed_seconds": round(elapsed_s, 1),
        "baseline_fp32": {k: v for k, v in base_gt.items() if k != "per_class"},
        "baseline_all_80_classes": base_gt["per_class"],
        "modes": mode_results,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"e2e_coco_{det_key}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"  [saved] {out_path}")
    return payload


# --------------------------------------------------------------------------- #
# 1. Ultralytics YOLO Runner (YOLOv8n, YOLOv5nu, YOLO11n)
# --------------------------------------------------------------------------- #
def eval_yolo_detector(
    det_key: str,
    weights: str,
    gt: COCO,
    imgs: list[dict[str, Any]],
    cat_ids_80: list[int],
    split_after: int | None = None,
    include_lowbit_sweep: bool = False,
    custom_modes: list[dict] | None = None,
    wire_samples: dict | None = None,
) -> dict[str, Any]:
    print(f"\n=== Evaluating {det_key} ({weights}, N={len(imgs)}, device={DEVICE}) ===")
    t0 = time.perf_counter()
    ym = YOLO(str(REPO / weights))
    # Verify exact 80-class -> COCO 1..90 ID bijection
    assert len(cat_ids_80) == 80
    assert gt.cats[cat_ids_80[0]]["name"] == ym.names[0] and gt.cats[cat_ids_80[5]]["name"] == ym.names[5]
    cat_map = np.array(cat_ids_80, dtype=np.int64)

    net = ym.model.to(DEVICE).eval()
    try:
        net.fuse()
    except Exception:
        pass
    info = ec.discover_ultralytics_split(net, split_after=split_after)
    modes = custom_modes or _standard_modes(include_lowbit_sweep=include_lowbit_sweep)

    base_coco_preds: list[dict] = []
    base_agr_preds: list[dict] = []
    mode_coco_preds = {m["key"]: [] for m in modes}
    mode_agr_preds = {m["key"]: [] for m in modes}
    mode_op_rows = {m["key"]: [] for m in modes}
    mode_wire_kib = {m["key"]: [] for m in modes}
    mode_spars = {m["key"]: [] for m in modes}

    img_ids = [im["id"] for im in imgs]
    step_500 = max(1, len(imgs) // 500)
    agr_id_set = {imgs[i]["id"] for i in range(0, len(imgs), step_500)}

    for idx, im in enumerate(imgs):
        iid = im["id"]
        bgr = cv2.imread(str(COCO_VAL_DIR / im["file_name"]))
        if bgr is None:
            continue
        lb, meta = ec.letterbox_image(bgr, new_shape=640, stride=32, auto=True)
        x = ec.bgr_to_model_tensor(lb, device=DEVICE)
        ohw, lhw, phw = (meta["orig_h"], meta["orig_w"]), (meta["lb_h"], meta["lb_w"]), (meta["pad_h"], meta["pad_w"])

        bb = ec.run_ultralytics_backbone(net, x, info)
        b_boxes, b_scores, b_cls0 = ec.run_ultralytics_neckhead(
            net, bb, info, conf=0.001, iou=0.7, max_det=300, orig_shape=ohw, lb_shape=lhw, pad_hw=phw
        )
        b_cats = cat_map[b_cls0] if len(b_cls0) else b_cls0
        _append_coco_preds(base_coco_preds, iid, b_boxes, b_scores, b_cats)
        b_op = _slice_op(b_boxes, b_scores, b_cats, 0.25)
        if iid in agr_id_set:
            _append_coco_preds(base_agr_preds, iid, b_op[0], b_op[1], b_op[2])

        measure_wire = (iid in agr_id_set)
        for ms in modes:
            mk = ms["key"]
            comp = _compress_map_by_mode(bb, ms)
            deq_map = {lid: comp[lid]["deq"] for lid in bb}
            c_boxes, c_scores, c_cls0 = ec.run_ultralytics_neckhead(
                net, deq_map, info, conf=0.001, iou=0.7, max_det=300, orig_shape=ohw, lb_shape=lhw, pad_hw=phw
            )
            c_cats = cat_map[c_cls0] if len(c_cls0) else c_cls0
            _append_coco_preds(mode_coco_preds[mk], iid, c_boxes, c_scores, c_cats)
            c_op = _slice_op(c_boxes, c_scores, c_cats, 0.25)
            mode_op_rows[mk].append(ec.compute_detection_metrics(b_op, c_op, iou_thr=0.5, mode="hungarian"))
            if iid in agr_id_set:
                _append_coco_preds(mode_agr_preds[mk], iid, c_op[0], c_op[1], c_op[2])
            if measure_wire:
                tot_el = sum(t.numel() for t in bb.values())
                sp = sum(comp[lid]["sparsity_frac"] * bb[lid].numel() for lid in bb) / float(tot_el)
                mode_spars[mk].append(sp)
                if isinstance(ms["bits"], dict):
                    # Sum per-layer compressed bytes honestly for mixed precision
                    tot_b = 0
                    for lid in sorted(bb.keys()):
                        _, bd = ec.serialize_sfp_packet(
                            {lid: comp[lid]}, meta["orig_h"], meta["orig_w"], meta["pad_h"], meta["pad_w"],
                            bits=comp[lid]["bits"], per_channel=ms["per_channel"], codec=ms["codec"], zstd_level=3,
                        )
                        tot_b += bd["total_bytes"]
                    mode_wire_kib[mk].append(tot_b / 1024.0)
                else:
                    _, bd = ec.serialize_sfp_packet(
                        comp, meta["orig_h"], meta["orig_w"], meta["pad_h"], meta["pad_w"],
                        bits=ms["bits"], per_channel=ms["per_channel"], codec=ms["codec"],
                        bitpack=ms["bitpack"], zstd_level=3,
                    )
                    mode_wire_kib[mk].append(bd["total_bytes"] / 1024.0)

        if (idx + 1) % 500 == 0 or (idx + 1) == len(imgs):
            print(f"  [{det_key}] {idx + 1}/{len(imgs)} ({time.perf_counter() - t0:.1f}s)")

    if wire_samples is not None:
        wire_samples.update(mode_wire_kib)
    del ym, net
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    return _finalize_detector_result(
        det_key,
        {
            "family": "YOLO (Ultralytics)",
            "weights": weights,
            "split_layers": info["split_layers"],
            "edge_params": info["edge_params"],
            "server_params": info["server_params"],
            "total_params": info["total_params"],
            "input_geometry": "LetterBox 640 (auto=True, stride=32)",
        },
        gt, img_ids, sorted(agr_id_set),
        base_coco_preds, base_agr_preds,
        modes, mode_coco_preds, mode_agr_preds, mode_op_rows, mode_wire_kib, mode_spars,
        time.perf_counter() - t0,
    )


# --------------------------------------------------------------------------- #
# 2. EfficientDet-D0 Runner (Native 512x512 & Controlled 640x640)
# --------------------------------------------------------------------------- #
def eval_effdet_detector(
    det_key: str,
    img_sz: int,
    gt: COCO,
    imgs: list[dict[str, Any]],
) -> dict[str, Any]:
    from effdet import create_model

    print(f"\n=== Evaluating {det_key} (tf_efficientdet_d0 @ {img_sz}x{img_sz}, N={len(imgs)}, device={DEVICE}) ===")
    t0 = time.perf_counter()
    bench = create_model("tf_efficientdet_d0", bench_task="predict", pretrained=True, image_size=(img_sz, img_sz)).to(DEVICE).eval()
    ed = bench.model
    edge_params = sum(p.numel() for p in ed.backbone.parameters())
    total_params = sum(p.numel() for p in ed.parameters())
    server_params = total_params - edge_params

    mean_t = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
    modes = _standard_modes(include_lowbit_sweep=False)

    # True isolated server forward for EfficientDet-D0: run backbone ONCE, then run fpn -> class/box -> postproc!
    # We use bench._post_process (or hook ed.backbone cleanly; let's call ed.fpn + heads + bench postprocess
    # via a lightweight backbone-bypass hook so backbone NEVER executes twice!).
    cached_feats: list[torch.Tensor] = []
    use_cached = [False]

    def _bypass_backbone(mod, inp, out):
        if use_cached[0]:
            return cached_feats
        return out

    # Note: to truly avoid running backbone twice, we run bench normally for baseline (capturing feats),
    # OR better: directly call bench's post-backbone path! Let's check: ed.fpn(feats) -> class_net, box_net -> post_process!
    # Wait: bench.forward(x) simply does:
    #   class_out, box_out = self.model(x)
    #   return _post_process(...)
    # Let's run ed.backbone(x) ONCE and swap ed.backbone temporarily with a dummy Identity lambda returning cached_feats!
    orig_backbone = ed.backbone

    class _CachedBackbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.feats: list[torch.Tensor] = []
        def forward(self, x):
            return self.feats

    stub_bb = _CachedBackbone()
    ed.backbone = stub_bb

    base_coco_preds: list[dict] = []
    base_agr_preds: list[dict] = []
    mode_coco_preds = {m["key"]: [] for m in modes}
    mode_agr_preds = {m["key"]: [] for m in modes}
    mode_op_rows = {m["key"]: [] for m in modes}
    mode_wire_kib = {m["key"]: [] for m in modes}
    mode_spars = {m["key"]: [] for m in modes}

    img_ids = [im["id"] for im in imgs]
    step_500 = max(1, len(imgs) // 500)
    agr_id_set = {imgs[i]["id"] for i in range(0, len(imgs), step_500)}

    def _parse_and_unscale(raw_np: np.ndarray, meta: dict[str, Any]):
        keep = raw_np[:, 4] >= 0.001
        a = raw_np[keep]
        if len(a) == 0:
            return np.empty((0, 4), np.float32), np.empty(0, np.float32), np.empty(0, np.int64)
        boxes = ec.unscale_boxes_from_header(
            a[:, :4], (meta["lb_h"], meta["lb_w"]), meta["orig_h"], meta["orig_w"],
            pad_h=meta["pad_h"], pad_w=meta["pad_w"],
        )
        return boxes, a[:, 4].astype(np.float32), a[:, 5].astype(np.int64)

    try:
        with torch.no_grad():
            for idx, im in enumerate(imgs):
                iid = im["id"]
                bgr = cv2.imread(str(COCO_VAL_DIR / im["file_name"]))
                if bgr is None:
                    continue
                lb, meta = ec.letterbox_image(bgr, new_shape=img_sz, stride=128, auto=False)
                x = (ec.bgr_to_model_tensor(lb, device=DEVICE) - mean_t) / std_t

                feats_list = list(orig_backbone(x))
                n_bb = len(feats_list)
                bb = {i: t for i, t in enumerate(feats_list)}

                # Baseline FP32 (pass a shallow copy because effdet BiFPN appends P6/P7 in-place!)
                stub_bb.feats = list(feats_list)
                b_raw = bench(x)[0].cpu().numpy()
                b_boxes, b_scores, b_cats = _parse_and_unscale(b_raw, meta)
                _append_coco_preds(base_coco_preds, iid, b_boxes, b_scores, b_cats)
                b_op = _slice_op(b_boxes, b_scores, b_cats, 0.25)
                if iid in agr_id_set:
                    _append_coco_preds(base_agr_preds, iid, b_op[0], b_op[1], b_op[2])

                measure_wire = (iid in agr_id_set)
                for ms in modes:
                    mk = ms["key"]
                    comp = _compress_map_by_mode(bb, ms)
                    stub_bb.feats = [comp[i]["deq"] for i in range(n_bb)]
                    c_raw = bench(x)[0].cpu().numpy()
                    c_boxes, c_scores, c_cats = _parse_and_unscale(c_raw, meta)
                    _append_coco_preds(mode_coco_preds[mk], iid, c_boxes, c_scores, c_cats)
                    c_op = _slice_op(c_boxes, c_scores, c_cats, 0.25)
                    mode_op_rows[mk].append(ec.compute_detection_metrics(b_op, c_op, iou_thr=0.5, mode="hungarian"))
                    if iid in agr_id_set:
                        _append_coco_preds(mode_agr_preds[mk], iid, c_op[0], c_op[1], c_op[2])
                    if measure_wire:
                        tot_el = sum(t.numel() for t in bb.values())
                        sp = sum(comp[i]["sparsity_frac"] * bb[i].numel() for i in bb) / float(tot_el)
                        mode_spars[mk].append(sp)
                        _, bd = ec.serialize_sfp_packet(
                            comp, meta["orig_h"], meta["orig_w"], meta["pad_h"], meta["pad_w"],
                            bits=ms["bits"], per_channel=ms["per_channel"], codec=ms["codec"],
                            bitpack=ms["bitpack"], zstd_level=3,
                        )
                        mode_wire_kib[mk].append(bd["total_bytes"] / 1024.0)

                if (idx + 1) % 500 == 0 or (idx + 1) == len(imgs):
                    print(f"  [{det_key}] {idx + 1}/{len(imgs)} ({time.perf_counter() - t0:.1f}s)")
    finally:
        ed.backbone = orig_backbone

    del bench, ed, orig_backbone
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    return _finalize_detector_result(
        det_key,
        {
            "family": "EfficientNet-B0 + BiFPN (effdet)",
            "weights": "tf_efficientdet_d0",
            "split_layers": ["P3(s8)", "P4(s16)", "P5(s32)"],
            "edge_params": int(edge_params),
            "server_params": int(server_params),
            "total_params": int(total_params),
            "input_geometry": f"LetterBox square {img_sz}x{img_sz}",
        },
        gt, img_ids, sorted(agr_id_set),
        base_coco_preds, base_agr_preds,
        modes, mode_coco_preds, mode_agr_preds, mode_op_rows, mode_wire_kib, mode_spars,
        time.perf_counter() - t0,
    )


# --------------------------------------------------------------------------- #
# 3. Torchvision FPN Runner (MobileNetV3-FPN native/640/320, RetinaNet-R50, Faster R-CNN-R50)
# --------------------------------------------------------------------------- #
def eval_torchvision_detector(
    det_key: str,
    ctor_name: str,
    gt: COCO,
    imgs: list[dict[str, Any]],
    override_640: bool = False,
) -> dict[str, Any]:
    print(f"\n=== Evaluating {det_key} ({ctor_name}, override_640={override_640}, N={len(imgs)}, device={DEVICE}) ===")
    t0 = time.perf_counter()
    model = getattr(tv_det, ctor_name)(weights="DEFAULT").to(DEVICE).eval()
    edge_params = sum(p.numel() for p in model.backbone.body.parameters())
    total_params = sum(p.numel() for p in model.parameters())
    server_params = total_params - edge_params
    return_layers = dict(getattr(model.backbone.body, "return_layers", {}))
    orig_min, orig_max = tuple(model.transform.min_size), int(model.transform.max_size)

    if override_640:
        model.transform.min_size = (640,)
        model.transform.max_size = 640

    modes = _standard_modes(include_lowbit_sweep=False)
    orig_body = model.backbone.body

    class _CachedBody(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.out_od: Any = None
        def forward(self, x):
            return self.out_od

    stub_body = _CachedBody()
    model.backbone.body = stub_body

    base_coco_preds: list[dict] = []
    base_agr_preds: list[dict] = []
    mode_coco_preds = {m["key"]: [] for m in modes}
    mode_agr_preds = {m["key"]: [] for m in modes}
    mode_op_rows = {m["key"]: [] for m in modes}
    mode_wire_kib = {m["key"]: [] for m in modes}
    mode_spars = {m["key"]: [] for m in modes}

    img_ids = [im["id"] for im in imgs]
    step_500 = max(1, len(imgs) // 500)
    agr_id_set = {imgs[i]["id"] for i in range(0, len(imgs), step_500)}

    def _run_server_from_feats(out_od: Any, x_img: torch.Tensor, meta: dict[str, Any] | None):
        stub_body.out_od = out_od
        o = model([x_img])[0]
        boxes = o["boxes"].cpu().numpy().astype(np.float32)
        scores = o["scores"].cpu().numpy().astype(np.float32)
        cats = o["labels"].cpu().numpy().astype(np.int64)
        if meta is not None and len(boxes) > 0:
            boxes = ec.unscale_boxes_from_header(
                boxes, (meta["lb_h"], meta["lb_w"]), meta["orig_h"], meta["orig_w"],
                pad_h=meta["pad_h"], pad_w=meta["pad_w"],
            )
        return boxes, scores, cats

    try:
        with torch.no_grad():
            for idx, im in enumerate(imgs):
                iid = im["id"]
                bgr = cv2.imread(str(COCO_VAL_DIR / im["file_name"]))
                if bgr is None:
                    continue
                if override_640:
                    lb, meta = ec.letterbox_image(bgr, new_shape=640, stride=32, auto=False)
                    rgb = lb[..., ::-1].copy()
                    pad_h, pad_w = meta["pad_h"], meta["pad_w"]
                else:
                    rgb = bgr[..., ::-1].copy()
                    meta = None
                    pad_h, pad_w = 0, 0

                x_img = torch.from_numpy(rgb.transpose(2, 0, 1)).to(DEVICE, dtype=torch.float32).div_(255.0)
                # Run transform + edge backbone ONCE!
                images_t, _ = model.transform([x_img], None)
                raw_od = orig_body(images_t.tensors)
                keys = list(raw_od.keys())
                bb = {i: raw_od[k] for i, k in enumerate(keys)}

                b_boxes, b_scores, b_cats = _run_server_from_feats(raw_od, x_img, meta)
                _append_coco_preds(base_coco_preds, iid, b_boxes, b_scores, b_cats)
                b_op = _slice_op(b_boxes, b_scores, b_cats, 0.25)
                if iid in agr_id_set:
                    _append_coco_preds(base_agr_preds, iid, b_op[0], b_op[1], b_op[2])

                measure_wire = (iid in agr_id_set)
                for ms in modes:
                    mk = ms["key"]
                    comp = _compress_map_by_mode(bb, ms)
                    new_od = type(raw_od)((k, comp[i]["deq"]) for i, k in enumerate(keys))
                    c_boxes, c_scores, c_cats = _run_server_from_feats(new_od, x_img, meta)
                    _append_coco_preds(mode_coco_preds[mk], iid, c_boxes, c_scores, c_cats)
                    c_op = _slice_op(c_boxes, c_scores, c_cats, 0.25)
                    mode_op_rows[mk].append(ec.compute_detection_metrics(b_op, c_op, iou_thr=0.5, mode="hungarian"))
                    if iid in agr_id_set:
                        _append_coco_preds(mode_agr_preds[mk], iid, c_op[0], c_op[1], c_op[2])
                    if measure_wire:
                        tot_el = sum(t.numel() for t in bb.values())
                        sp = sum(comp[i]["sparsity_frac"] * bb[i].numel() for i in bb) / float(tot_el)
                        mode_spars[mk].append(sp)
                        _, bd = ec.serialize_sfp_packet(
                            comp, bgr.shape[0], bgr.shape[1], pad_h, pad_w,
                            bits=ms["bits"], per_channel=ms["per_channel"], codec=ms["codec"],
                            bitpack=ms["bitpack"], zstd_level=3,
                        )
                        mode_wire_kib[mk].append(bd["total_bytes"] / 1024.0)

                if (idx + 1) % 500 == 0 or (idx + 1) == len(imgs):
                    print(f"  [{det_key}] {idx + 1}/{len(imgs)} ({time.perf_counter() - t0:.1f}s)")
    finally:
        model.backbone.body = orig_body

    del model, orig_body
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    return _finalize_detector_result(
        det_key,
        {
            "family": "Torchvision FPN",
            "ctor": ctor_name,
            "backbone_return_layers": return_layers,
            "edge_params": int(edge_params),
            "server_params": int(server_params),
            "total_params": int(total_params),
            "input_geometry": "LetterBox square 640x640" if override_640 else f"Native transform min={orig_min}, max={orig_max}",
        },
        gt, img_ids, sorted(agr_id_set),
        base_coco_preds, base_agr_preds,
        modes, mode_coco_preds, mode_agr_preds, mode_op_rows, mode_wire_kib, mode_spars,
        time.perf_counter() - t0,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models",
        nargs="+",
        default=["yolov8n", "yolov5nu", "yolo11n", "effdet_d0_512", "effdet_d0_640", "mnv3_fpn_800", "mnv3_fpn_640", "mnv3_320"],
        help="Detector keys to evaluate",
    )
    ap.add_argument("--limit", type=int, default=None, help="Optional image limit (None = full 5,000 val2017)")
    ap.add_argument("--skip-existing", action="store_true", help="Skip models whose output JSON already exists")
    args = ap.parse_args()

    gt, imgs, cat_ids_80 = _load_coco_index(limit=args.limit)
    print(f"Loaded COCO val2017 index: {len(imgs)} images | device={DEVICE}")

    for key in args.models:
        out_path = OUT_DIR / f"e2e_coco_{key}.json"
        if args.skip_existing and out_path.exists():
            print(f"[skip] {out_path.name} already exists.")
            continue

        if key == "yolov8n":
            eval_yolo_detector(key, "yolov8n.pt", gt, imgs, cat_ids_80, split_after=None, include_lowbit_sweep=True)
        elif key == "yolov5nu":
            eval_yolo_detector(key, "yolov5nu.pt", gt, imgs, cat_ids_80, split_after=None, include_lowbit_sweep=False)
        elif key == "yolov5nu_sppf":
            eval_yolo_detector(key, "yolov5nu.pt", gt, imgs, cat_ids_80, split_after=9, include_lowbit_sweep=False)
        elif key == "yolo11n":
            eval_yolo_detector(key, "yolo11n.pt", gt, imgs, cat_ids_80, split_after=None, include_lowbit_sweep=False)
        elif key == "effdet_d0_512":
            eval_effdet_detector(key, 512, gt, imgs)
        elif key == "effdet_d0_640":
            eval_effdet_detector(key, 640, gt, imgs)
        elif key == "mnv3_fpn_800":
            eval_torchvision_detector(key, "fasterrcnn_mobilenet_v3_large_fpn", gt, imgs, override_640=False)
        elif key == "mnv3_fpn_640":
            eval_torchvision_detector(key, "fasterrcnn_mobilenet_v3_large_fpn", gt, imgs, override_640=True)
        elif key == "mnv3_320":
            eval_torchvision_detector(key, "fasterrcnn_mobilenet_v3_large_320_fpn", gt, imgs, override_640=False)
        elif key == "retinanet_r50":
            eval_torchvision_detector(key, "retinanet_resnet50_fpn", gt, imgs, override_640=False)
        elif key == "fasterrcnn_r50":
            eval_torchvision_detector(key, "fasterrcnn_resnet50_fpn", gt, imgs, override_640=False)
        else:
            raise ValueError(f"Unknown model key: {key}")


if __name__ == "__main__":
    main()
