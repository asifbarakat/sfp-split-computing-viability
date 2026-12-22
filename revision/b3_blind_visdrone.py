#!/usr/bin/env python3
"""
b3_blind_visdrone.py — Blind Cross-Domain Evaluation on VisDrone2019-DET-test-dev (B3 / R4.6)
==============================================================================================
Addresses Reviewer 4 Point R4.6 with complete separation of model selection and evaluation:
  - Model weights/visdrone_yolov8n.pt were fine-tuned on VisDrone-train (6,471) and
    checkpoint-selected on VisDrone-val (548).
  - Final evaluation here runs STRICTLY on untouched VisDrone2019-DET-test-dev (1,610 public-GT
    images) using eval_core.py (Rule-3 zero-oracle-mask nudged quantization & SFP2 wire framing).
  - Reports official pycocotools GT mAP@50, mAP@50:95, AP_S/M/L, ALL 10 VisDrone per-class APs,
    Precision/Recall/F1, Surplus FP/Missed FN, Fidelity F & Symmetric F_sym, and Layer-4 ablation.
  - ALSO runs an un-finetuned COCO-on-VisDrone zero-shot control (stock yolov8n.pt never trained
    on VisDrone) over the 6 overlapping surveillance super-classes to prove tau=0.05 threshold
    transfer is independent of VisDrone task fine-tuning.

Output: pi5_results/b3_blind_visdrone.json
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
from ultralytics import YOLO

import eval_core as ec

REPO = Path(__file__).resolve().parent
VD_TEST_DIR = REPO / "datasets" / "visdrone" / "VisDrone2019-DET-test-dev"
OUT_JSON = REPO / "pi5_results" / "b3_blind_visdrone.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

VD_CLASSES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor",
]

# Overlapping surveillance class mapping for un-finetuned COCO yolov8n.pt zero-shot control:
# Map both COCO predictions and VisDrone GT into 6 unified class IDs (1..6):
#   1: person (COCO 0 <-> VD pedestrian 0, people 1)
#   2: bicycle (COCO 1 <-> VD bicycle 2)
#   3: car (COCO 2 <-> VD car 3, van 4)
#   4: motorcycle (COCO 3 <-> VD motor 9)
#   5: bus (COCO 5 <-> VD bus 8)
#   6: truck (COCO 7 <-> VD truck 5)
COCO80_TO_SHARED = {0: 1, 1: 2, 2: 3, 3: 4, 5: 5, 7: 6}
VD10_TO_SHARED = {0: 1, 1: 1, 2: 2, 3: 3, 4: 3, 5: 6, 8: 5, 9: 4}
SHARED_NAMES = {1: "person", 2: "bicycle", 3: "car/van", 4: "motorcycle", 5: "bus", 6: "truck"}


def build_visdrone_coco_gt(
    root: Path,
    limit: int | None = None,
    shared_only: bool = False,
) -> tuple[COCO, list[dict[str, Any]]]:
    img_dir = root / "images"
    ann_dir = root / "annotations"
    img_paths = sorted(img_dir.glob("*.jpg"))
    if limit is not None:
        img_paths = img_paths[:limit]

    gt = COCO()
    images_meta = []
    annotations = []
    ann_id = 1

    for iid, ip in enumerate(img_paths, 1):
        im = cv2.imread(str(ip))
        if im is None:
            continue
        h, w = im.shape[:2]
        images_meta.append({"id": iid, "file_name": ip.name, "height": h, "width": w, "path": str(ip)})
        ap = ann_dir / (ip.stem + ".txt")
        if not ap.exists():
            continue
        for line in ap.read_text(encoding="utf-8").strip().splitlines():
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            bx, by, bw, bh, score, cat = map(int, parts[:6])
            if score == 0 or cat < 1 or cat > 10 or bw <= 0 or bh <= 0:
                continue
            cls0 = cat - 1
            if shared_only:
                if cls0 not in VD10_TO_SHARED:
                    continue
                cid = VD10_TO_SHARED[cls0]
            else:
                cid = cat  # 1..10
            annotations.append({
                "id": ann_id,
                "image_id": iid,
                "category_id": cid,
                "bbox": [float(bx), float(by), float(bw), float(bh)],
                "area": float(bw * bh),
                "iscrowd": 0,
            })
            ann_id += 1

    if shared_only:
        cats = [{"id": cid, "name": name} for cid, name in sorted(SHARED_NAMES.items())]
    else:
        cats = [{"id": i + 1, "name": nm} for i, nm in enumerate(VD_CLASSES)]

    gt.dataset = {"images": images_meta, "annotations": annotations, "categories": cats}
    gt.createIndex()
    return gt, images_meta


def _eval_gt(gt: COCO, pred_chunks: list[np.ndarray], img_ids: list[int]) -> dict[str, Any]:
    if not pred_chunks:
        return {"map5095": 0.0, "map50": 0.0, "map75": 0.0, "ap_s": 0.0, "ap_m": 0.0, "ap_l": 0.0, "per_class": {}}
    arr = np.vstack(pred_chunks)
    dt = gt.loadRes(arr)
    ev = COCOeval(gt, dt, "bbox")
    ev.params.imgIds = sorted(set(img_ids))
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    prec = ev.eval["precision"]
    cids = ev.params.catIds
    names = {c["id"]: c["name"] for c in gt.loadCats(cids)}
    per_cls = {}
    for k, cid in enumerate(cids):
        p95 = prec[:, :, k, 0, 2]
        p50 = prec[0, :, k, 0, 2]
        per_cls[names[cid]] = {
            "map50": round(float(np.mean(p50[p50 > -1])) if np.any(p50 > -1) else float("nan"), 4),
            "map5095": round(float(np.mean(p95[p95 > -1])) if np.any(p95 > -1) else float("nan"), 4),
        }
    out = {
        "map5095": round(float(ev.stats[0]), 4),
        "map50": round(float(ev.stats[1]), 4),
        "map75": round(float(ev.stats[2]), 4),
        "ap_s": round(float(ev.stats[3]), 4),
        "ap_m": round(float(ev.stats[4]), 4),
        "ap_l": round(float(ev.stats[5]), 4),
        "per_class": per_cls,
    }
    del arr, dt, ev
    pred_chunks.clear()
    gc.collect()
    return out


def _append_preds(out_chunks: list[np.ndarray], iid: int, boxes: np.ndarray, scores: np.ndarray, cids: np.ndarray) -> None:
    if len(boxes) == 0:
        return
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    valid = (w > 0.0) & (h > 0.0)
    if not np.any(valid):
        return
    arr = np.empty((int(valid.sum()), 7), dtype=np.float32)
    arr[:, 0] = float(iid)
    arr[:, 1] = boxes[valid, 0]
    arr[:, 2] = boxes[valid, 1]
    arr[:, 3] = w[valid]
    arr[:, 4] = h[valid]
    arr[:, 5] = scores[valid]
    arr[:, 6] = cids[valid]
    out_chunks.append(arr)


def _slice_op(boxes, scores, cids, conf=0.25):
    if len(scores) == 0:
        return np.empty((0, 4), np.float32), np.empty(0, np.float32), np.empty(0, np.int64)
    m = scores >= conf
    return boxes[m], scores[m], cids[m]


def run_finetuned_blind(limit: int | None = None) -> dict[str, Any]:
    print(f"\n[1/2] Fine-tuned visdrone_yolov8n.pt on BLIND VisDrone2019-DET-test-dev (device={DEVICE})...")
    gt, imgs = build_visdrone_coco_gt(VD_TEST_DIR, limit=limit, shared_only=False)
    img_ids = [im["id"] for im in imgs]
    print(f"  Loaded {len(imgs)} blind test-dev images, {len(gt.dataset['annotations']):,} GT boxes.")

    ym = YOLO(str(REPO / "weights" / "visdrone_yolov8n.pt"))
    net = ym.model.to(DEVICE).eval()
    try:
        net.fuse()
    except Exception:
        pass
    info = ec.discover_ultralytics_split(net)

    modes = [
        ("sfp_dense_int8", 8, False, 0.05, None, "none"),
        ("sfp_6bpc_zstd", 6, True, 0.05, None, "zstd"),
        ("sfp_6bpc_p7", 6, True, 0.0, 7.0, "zstd"),
        ("sfp_4bpc_zstd", 4, True, 0.05, None, "zstd"),
        ("ablate_no_L4", 8, False, 0.05, None, "none"),
    ]

    base_preds: list[dict] = []
    mode_preds = {m[0]: [] for m in modes}
    mode_op = {m[0]: [] for m in modes}
    mode_wire = {m[0]: [] for m in modes}
    mode_spars = {m[0]: [] for m in modes}

    t0 = time.perf_counter()
    step_wire = max(1, len(imgs) // 300)

    for idx, im in enumerate(imgs):
        iid = im["id"]
        bgr = cv2.imread(im["path"])
        lb, meta = ec.letterbox_image(bgr, new_shape=640, stride=32, auto=True)
        x = ec.bgr_to_model_tensor(lb, device=DEVICE)
        ohw, lhw, phw = (meta["orig_h"], meta["orig_w"]), (meta["lb_h"], meta["lb_w"]), (meta["pad_h"], meta["pad_w"])

        bb = ec.run_ultralytics_backbone(net, x, info)
        b_boxes, b_scores, b_cls0 = ec.run_ultralytics_neckhead(
            net, bb, info, conf=0.001, iou=0.7, max_det=500, orig_shape=ohw, lb_shape=lhw, pad_hw=phw
        )
        b_cids = b_cls0 + 1  # VisDrone 1..10
        _append_preds(base_preds, iid, b_boxes, b_scores, b_cids)
        b_op = _slice_op(b_boxes, b_scores, b_cids, 0.25)

        do_wire = (idx % step_wire == 0)
        for mname, bits, pc, tau, apct, codec in modes:
            comp = {lid: ec.compress_sfp_tensor(t, tau=tau, bits=bits, per_channel=pc, adaptive_pct=apct) for lid, t in bb.items()}
            deq = {lid: (torch.zeros_like(comp[lid]["deq"]) if (mname == "ablate_no_L4" and lid == 4) else comp[lid]["deq"]) for lid in bb}
            c_boxes, c_scores, c_cls0 = ec.run_ultralytics_neckhead(
                net, deq, info, conf=0.001, iou=0.7, max_det=500, orig_shape=ohw, lb_shape=lhw, pad_hw=phw
            )
            c_cids = c_cls0 + 1
            _append_preds(mode_preds[mname], iid, c_boxes, c_scores, c_cids)
            c_op = _slice_op(c_boxes, c_scores, c_cids, 0.25)
            mode_op[mname].append(ec.compute_detection_metrics(b_op, c_op, iou_thr=0.5, mode="hungarian"))
            if do_wire and mname != "ablate_no_L4":
                tot_e = sum(t.numel() for t in bb.values())
                mode_spars[mname].append(sum(comp[l]["sparsity_frac"] * bb[l].numel() for l in bb) / float(tot_e))
                _, bd = ec.serialize_sfp_packet(
                    comp, meta["orig_h"], meta["orig_w"], meta["pad_h"], meta["pad_w"],
                    bits=bits, per_channel=pc, codec=codec, zstd_level=3,
                )
                mode_wire[mname].append(bd["total_bytes"] / 1024.0)

        if (idx + 1) % 300 == 0 or (idx + 1) == len(imgs):
            print(f"  [blind test-dev] {idx + 1}/{len(imgs)} ({time.perf_counter() - t0:.1f}s)")

    base_gt = _eval_gt(gt, base_preds, img_ids)
    print(f"  BASELINE FP32 -> mAP@50={base_gt['map50']:.4f} | mAP@50:95={base_gt['map5095']:.4f} | AP_S={base_gt['ap_s']:.4f}")

    res_modes = {}
    for mname, *_ in modes:
        cgt = _eval_gt(gt, mode_preds[mname], img_ids)
        op = ec.aggregate_detection_metrics(mode_op[mname])
        w_kib = round(float(np.mean(mode_wire[mname])), 1) if mode_wire[mname] else None
        sp = round(float(np.mean(mode_spars[mname]) * 100.0), 2) if mode_spars[mname] else None
        res_modes[mname] = {
            "mean_wire_kib": w_kib,
            "mean_sparsity_pct": sp,
            "gt": {k: v for k, v in cgt.items() if k != "per_class"},
            "delta_map50": round(cgt["map50"] - base_gt["map50"], 4),
            "delta_map5095": round(cgt["map5095"] - base_gt["map5095"], 4),
            "per_class_10": cgt["per_class"],
            "operational_conf025": op,
        }
        print(
            f"  {mname:<16s} | wire={str(w_kib):>5s} KiB | mAP50={cgt['map50']:.4f} ({res_modes[mname]['delta_map50']:+.4f}) | "
            f"mAP50:95={cgt['map5095']:.4f} ({res_modes[mname]['delta_map5095']:+.4f}) | "
            f"F1={op['micro_f1']*100:.2f}% | F_sym={op['fidelity_sym']['mean']*100:.2f}%"
        )

    del ym, net
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    return {
        "split": "VisDrone2019-DET-test-dev (untouched blind public-GT test set)",
        "n_images": len(imgs),
        "n_gt_annotations": len(gt.dataset["annotations"]),
        "baseline_fp32": base_gt,
        "modes": res_modes,
    }


def run_zeroshot_coco_control(limit: int | None = None) -> dict[str, Any]:
    print(f"\n[2/2] Un-finetuned COCO yolov8n.pt ZERO-SHOT control on VisDrone2019-DET-test-dev...")
    gt, imgs = build_visdrone_coco_gt(VD_TEST_DIR, limit=limit, shared_only=True)
    img_ids = [im["id"] for im in imgs]

    ym = YOLO(str(REPO / "yolov8n.pt"))
    net = ym.model.to(DEVICE).eval()
    try:
        net.fuse()
    except Exception:
        pass
    info = ec.discover_ultralytics_split(net)

    modes = [
        ("sfp_dense_int8", 8, False, 0.05, None, "none"),
        ("sfp_6bpc_zstd", 6, True, 0.05, None, "zstd"),
    ]
    base_preds: list[dict] = []
    mode_preds = {m[0]: [] for m in modes}
    mode_op = {m[0]: [] for m in modes}

    def _map_shared(boxes, scores, cls0):
        if len(cls0) == 0:
            return np.empty((0, 4), np.float32), np.empty(0, np.float32), np.empty(0, np.int64)
        keep_idx = [i for i, c in enumerate(cls0) if int(c) in COCO80_TO_SHARED]
        if not keep_idx:
            return np.empty((0, 4), np.float32), np.empty(0, np.float32), np.empty(0, np.int64)
        mapped = np.array([COCO80_TO_SHARED[int(cls0[i])] for i in keep_idx], dtype=np.int64)
        return boxes[keep_idx], scores[keep_idx], mapped

    t0 = time.perf_counter()
    for idx, im in enumerate(imgs):
        iid = im["id"]
        bgr = cv2.imread(im["path"])
        lb, meta = ec.letterbox_image(bgr, new_shape=640, stride=32, auto=True)
        x = ec.bgr_to_model_tensor(lb, device=DEVICE)
        ohw, lhw, phw = (meta["orig_h"], meta["orig_w"]), (meta["lb_h"], meta["lb_w"]), (meta["pad_h"], meta["pad_w"])

        bb = ec.run_ultralytics_backbone(net, x, info)
        b_boxes, b_scores, b_cls0 = ec.run_ultralytics_neckhead(
            net, bb, info, conf=0.001, iou=0.7, max_det=300, orig_shape=ohw, lb_shape=lhw, pad_hw=phw
        )
        sb, ss, sc = _map_shared(b_boxes, b_scores, b_cls0)
        _append_preds(base_preds, iid, sb, ss, sc)
        b_op = _slice_op(b_boxes, b_scores, b_cls0, 0.25)

        for mname, bits, pc, tau, apct, codec in modes:
            comp = {lid: ec.compress_sfp_tensor(t, tau=tau, bits=bits, per_channel=pc, adaptive_pct=apct) for lid, t in bb.items()}
            deq = {lid: comp[lid]["deq"] for lid in bb}
            c_boxes, c_scores, c_cls0 = ec.run_ultralytics_neckhead(
                net, deq, info, conf=0.001, iou=0.7, max_det=300, orig_shape=ohw, lb_shape=lhw, pad_hw=phw
            )
            csb, css, csc = _map_shared(c_boxes, c_scores, c_cls0)
            _append_preds(mode_preds[mname], iid, csb, css, csc)
            c_op = _slice_op(c_boxes, c_scores, c_cls0, 0.25)
            mode_op[mname].append(ec.compute_detection_metrics(b_op, c_op, iou_thr=0.5, mode="hungarian"))

        if (idx + 1) % 400 == 0 or (idx + 1) == len(imgs):
            print(f"  [zero-shot COCO->VisDrone] {idx + 1}/{len(imgs)} ({time.perf_counter() - t0:.1f}s)")

    base_gt = _eval_gt(gt, base_preds, img_ids)
    res_modes = {}
    for mname, *_ in modes:
        cgt = _eval_gt(gt, mode_preds[mname], img_ids)
        op = ec.aggregate_detection_metrics(mode_op[mname])
        res_modes[mname] = {
            "gt_6_shared_classes": {k: v for k, v in cgt.items() if k != "per_class"},
            "delta_map50": round(cgt["map50"] - base_gt["map50"], 4),
            "delta_map5095": round(cgt["map5095"] - base_gt["map5095"], 4),
            "operational_conf025": op,
        }
        print(
            f"  [zero-shot] {mname:<16s} | shared mAP50={cgt['map50']:.4f} ({res_modes[mname]['delta_map50']:+.4f}) | "
            f"F1={op['micro_f1']*100:.2f}% | F_sym={op['fidelity_sym']['mean']*100:.2f}%"
        )

    return {
        "description": "Stock COCO yolov8n.pt (NEVER fine-tuned on VisDrone) evaluated directly on VisDrone2019-DET-test-dev",
        "n_images": len(imgs),
        "baseline_fp32_6_shared": base_gt,
        "modes": res_modes,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    t_all = time.perf_counter()
    ft = run_finetuned_blind(limit=args.limit)
    zs = run_zeroshot_coco_control(limit=args.limit)

    payload = {
        "device": DEVICE,
        "elapsed_seconds": round(time.perf_counter() - t_all, 1),
        "finetuned_blind_test_dev": ft,
        "zeroshot_coco_on_visdrone_control": zs,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[DONE in {payload['elapsed_seconds']}s] Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
