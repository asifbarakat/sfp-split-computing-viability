#!/usr/bin/env python3
"""
b3_unified_codecs.py — Unified Equivalent-Condition Pixel Codec Benchmark (B3 / R4.4, R4.9)
===========================================================================================
Evaluates JPEG (Q85, Q75, Q50, Q30, Q15) and All-Intra H.264 / H.265 (CRF 18, 24, 30, 34)
under the EXACT SAME eval_core.py LetterBox geometry, YOLOv8n detector, operational metric
suite (Precision, Recall, F1, Surplus FP, Missed FN, F, F_sym, Mean IoU), and official
pycocotools COCO val2017 GT mAP@50 / mAP@50:95 / AP_S/M/L as SFP!

  - Full N=5,000 COCO val2017 GT mAP + operational metrics for Master Table points:
      JPEG Q85, JPEG Q75, JPEG Q50 (plus uncompressed baseline FP32).
  - Full codec sweep (JPEG Q85/75/50/30/15 + All-Intra H.264 CRF 18/24/30/34 +
      All-Intra H.265 CRF 18/24/30/34) on n=500 seeded COCO val2017 images (seed=42)
      with in-process PyAV libx264/libx265 (measuring exact bitstream bytes & encode/decode ms).

Output: pi5_results/b3_unified_codecs.json
"""
from __future__ import annotations

import argparse
import gc
import io
import json
import random
import time
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import torch
from ultralytics import YOLO

import eval_core as ec

REPO = Path(__file__).resolve().parent
COCO_VAL_DIR = REPO / "datasets" / "coco" / "images" / "val2017"
COCO_VAL_ANN = REPO / "datasets" / "coco" / "annotations" / "instances_val2017.json"
OUT_JSON = REPO / "pi5_results" / "b3_unified_codecs.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def roundtrip_jpeg(img_bgr: np.ndarray, quality: int) -> tuple[np.ndarray, int, float, float]:
    t0 = time.perf_counter()
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    enc_ms = (time.perf_counter() - t0) * 1000.0
    assert ok
    n_bytes = int(buf.size)
    t1 = time.perf_counter()
    dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    dec_ms = (time.perf_counter() - t1) * 1000.0
    return dec, n_bytes, enc_ms, dec_ms


def roundtrip_video_intra(img_bgr: np.ndarray, codec_name: str, crf: int) -> tuple[np.ndarray, int, float, float]:
    """Encode/decode a single all-intra H.264 or H.265 frame in memory using PyAV."""
    h, w = img_bgr.shape[:2]
    # Ensure even dimensions (LetterBox stride=32 already guarantees multiples of 32!)
    assert h % 2 == 0 and w % 2 == 0
    rgb = np.ascontiguousarray(img_bgr[..., ::-1])

    t0 = time.perf_counter()
    bio = io.BytesIO()
    fmt = "h264" if codec_name == "libx264" else "hevc"
    with av.open(bio, mode="w", format=fmt) as out_c:
        stream = out_c.add_stream(codec_name, rate=30)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        opts = {"crf": str(crf), "preset": "medium"}
        if codec_name == "libx265":
            opts["log-level"] = "error"
        stream.options = opts
        frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        for pkt in stream.encode(frame):
            out_c.mux(pkt)
        for pkt in stream.encode():
            out_c.mux(pkt)
    enc_ms = (time.perf_counter() - t0) * 1000.0
    raw_bytes = bio.getvalue()
    n_bytes = len(raw_bytes)

    t1 = time.perf_counter()
    dec_bgr = None
    with av.open(io.BytesIO(raw_bytes), mode="r", format=fmt) as in_c:
        for fr in in_c.decode(video=0):
            dec_bgr = fr.to_ndarray(format="bgr24")
            break
    dec_ms = (time.perf_counter() - t1) * 1000.0
    assert dec_bgr is not None, f"Failed to decode {codec_name} CRF {crf}"
    return dec_bgr, n_bytes, enc_ms, dec_ms


def _eval_gt(gt: COCO, pred_chunks: list[np.ndarray], img_ids: list[int]) -> dict[str, float]:
    if not pred_chunks:
        return {"map5095": 0.0, "map50": 0.0, "map75": 0.0, "ap_s": 0.0, "ap_m": 0.0, "ap_l": 0.0}
    arr = np.vstack(pred_chunks)
    dt = gt.loadRes(arr)
    ev = COCOeval(gt, dt, "bbox")
    ev.params.imgIds = sorted(set(img_ids))
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    out = {
        "map5095": round(float(ev.stats[0]), 4),
        "map50": round(float(ev.stats[1]), 4),
        "map75": round(float(ev.stats[2]), 4),
        "ap_s": round(float(ev.stats[3]), 4),
        "ap_m": round(float(ev.stats[4]), 4),
        "ap_l": round(float(ev.stats[5]), 4),
    }
    del arr, dt, ev
    pred_chunks.clear()
    gc.collect()
    return out


def _append_preds(out_chunks: list[np.ndarray], iid: int, boxes: np.ndarray, scores: np.ndarray, cats: np.ndarray) -> None:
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
    arr[:, 6] = cats[valid]
    out_chunks.append(arr)


def _slice_op(boxes, scores, cats, conf=0.25):
    if len(scores) == 0:
        return np.empty((0, 4), np.float32), np.empty(0, np.float32), np.empty(0, np.int64)
    m = scores >= conf
    return boxes[m], scores[m], cats[m]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-full", type=int, default=5000, help="Full JPEG master-table eval N (default 5000)")
    ap.add_argument("--limit-sweep", type=int, default=500, help="Full codec sweep (JPEG+H264+H265) N (default 500)")
    args = ap.parse_args()

    gt = COCO(str(COCO_VAL_ANN))
    all_imgs = sorted(gt.dataset["images"], key=lambda x: x["id"])[: args.limit_full]
    cat_map = np.array(sorted(gt.getCatIds()), dtype=np.int64)

    ym = YOLO(str(REPO / "yolov8n.pt"))
    net = ym.model.to(DEVICE).eval()
    try:
        net.fuse()
    except Exception:
        pass

    # Select seeded 500-image subset for the complete 13-point JPEG + H.264 + H.265 sweep
    sweep_ids = {im["id"] for im in random.Random(42).sample(all_imgs, min(args.limit_sweep, len(all_imgs)))}

    full_codecs = [
        ("jpeg_q85", "JPEG (Q85)", "jpeg", 85),
        ("jpeg_q75", "JPEG (Q75)", "jpeg", 75),
        ("jpeg_q50", "JPEG (Q50)", "jpeg", 50),
    ]
    sweep_only_codecs = [
        ("jpeg_q30", "JPEG (Q30)", "jpeg", 30),
        ("jpeg_q15", "JPEG (Q15)", "jpeg", 15),
        ("h264_crf18", "H.264 All-Intra (CRF 18)", "libx264", 18),
        ("h264_crf24", "H.264 All-Intra (CRF 24)", "libx264", 24),
        ("h264_crf30", "H.264 All-Intra (CRF 30)", "libx264", 30),
        ("h264_crf34", "H.264 All-Intra (CRF 34)", "libx264", 34),
        ("h265_crf18", "H.265 All-Intra (CRF 18)", "libx265", 18),
        ("h265_crf24", "H.265 All-Intra (CRF 24)", "libx265", 24),
        ("h265_crf30", "H.265 All-Intra (CRF 30)", "libx265", 30),
        ("h265_crf34", "H.265 All-Intra (CRF 34)", "libx265", 34),
    ]
    all_codecs = full_codecs + sweep_only_codecs

    base_full_preds: list[dict] = []
    base_sweep_preds: list[dict] = []
    full_preds = {c[0]: [] for c in full_codecs}
    full_op = {c[0]: [] for c in full_codecs}
    full_kib = {c[0]: [] for c in full_codecs}

    sweep_preds = {c[0]: [] for c in all_codecs}
    sweep_op = {c[0]: [] for c in all_codecs}
    sweep_kib = {c[0]: [] for c in all_codecs}
    sweep_enc_ms = {c[0]: [] for c in all_codecs}
    sweep_dec_ms = {c[0]: [] for c in all_codecs}

    print(f"Running unified pixel-codec benchmark (full JPEG N={len(all_imgs)}, H.264/H.265 sweep N={len(sweep_ids)}) on {DEVICE}...")
    t0 = time.perf_counter()

    for idx, im in enumerate(all_imgs):
        iid = im["id"]
        in_sweep = iid in sweep_ids
        bgr = cv2.imread(str(COCO_VAL_DIR / im["file_name"]))
        if bgr is None:
            continue
        lb, meta = ec.letterbox_image(bgr, new_shape=640, stride=32, auto=True)
        ohw, phw = (meta["orig_h"], meta["orig_w"]), (meta["pad_h"], meta["pad_w"])

        x_base = ec.bgr_to_model_tensor(lb, device=DEVICE)
        b_boxes, b_scores, b_cls0 = ec.run_ultralytics_full(net, x_base, conf=0.001, iou=0.7, max_det=300, orig_shape=ohw, pad_hw=phw)
        b_cats = cat_map[b_cls0] if len(b_cls0) else b_cls0
        _append_preds(base_full_preds, iid, b_boxes, b_scores, b_cats)
        b_op = _slice_op(b_boxes, b_scores, b_cats, 0.25)
        if in_sweep:
            _append_preds(base_sweep_preds, iid, b_boxes, b_scores, b_cats)

        active = all_codecs if in_sweep else full_codecs
        for key, label, ctype, param in active:
            if ctype == "jpeg":
                dec, nb, ems, dms = roundtrip_jpeg(lb, param)
            else:
                dec, nb, ems, dms = roundtrip_video_intra(lb, ctype, param)
            x_c = ec.bgr_to_model_tensor(dec, device=DEVICE)
            c_boxes, c_scores, c_cls0 = ec.run_ultralytics_full(net, x_c, conf=0.001, iou=0.7, max_det=300, orig_shape=ohw, pad_hw=phw)
            c_cats = cat_map[c_cls0] if len(c_cls0) else c_cls0
            c_op = _slice_op(c_boxes, c_scores, c_cats, 0.25)
            m = ec.compute_detection_metrics(b_op, c_op, iou_thr=0.5, mode="hungarian")

            if key in full_preds:
                _append_preds(full_preds[key], iid, c_boxes, c_scores, c_cats)
                full_op[key].append(m)
                full_kib[key].append(nb / 1024.0)
            if in_sweep:
                _append_preds(sweep_preds[key], iid, c_boxes, c_scores, c_cats)
                sweep_op[key].append(m)
                sweep_kib[key].append(nb / 1024.0)
                sweep_enc_ms[key].append(ems)
                sweep_dec_ms[key].append(dms)

        if (idx + 1) % 500 == 0 or (idx + 1) == len(all_imgs):
            print(f"  progress: {idx + 1}/{len(all_imgs)} ({time.perf_counter() - t0:.1f}s)")

    full_ids = [im["id"] for im in all_imgs]
    sweep_id_list = sorted(sweep_ids)

    base_full_gt = _eval_gt(gt, base_full_preds, full_ids)
    base_sweep_gt = _eval_gt(gt, base_sweep_preds, sweep_id_list)

    full_summary = {}
    print("\n=== FULL COCO val2017 MASTER TABLE JPEG ROWS (N=5,000) ===")
    for key, label, *_ in full_codecs:
        cgt = _eval_gt(gt, full_preds[key], full_ids)
        op = ec.aggregate_detection_metrics(full_op[key])
        kb = np.array(full_kib[key])
        full_summary[key] = {
            "label": label,
            "mean_kib": round(float(kb.mean()), 2),
            "std_kib": round(float(kb.std(ddof=1)), 2),
            "coco_gt": cgt,
            "delta_map50": round(cgt["map50"] - base_full_gt["map50"], 4),
            "delta_map5095": round(cgt["map5095"] - base_full_gt["map5095"], 4),
            "operational_conf025": op,
        }
        print(
            f"  {label:<14s} | {kb.mean():5.1f} KiB | mAP50={cgt['map50']:.4f} ({full_summary[key]['delta_map50']:+.4f}) | "
            f"mAP50:95={cgt['map5095']:.4f} | F1={op['micro_f1']*100:.2f}% | F_sym={op['fidelity_sym']['mean']*100:.2f}%"
        )

    sweep_summary = {}
    print("\n=== UNIFIED CODEC SWEEP (n=500 COCO val2017, seed=42) ===")
    for key, label, *_ in all_codecs:
        cgt = _eval_gt(gt, sweep_preds[key], sweep_id_list)
        op = ec.aggregate_detection_metrics(sweep_op[key])
        kb = np.array(sweep_kib[key])
        sweep_summary[key] = {
            "label": label,
            "mean_kib": round(float(kb.mean()), 2),
            "std_kib": round(float(kb.std(ddof=1)), 2),
            "mean_enc_ms_cpu": round(float(np.mean(sweep_enc_ms[key])), 2),
            "mean_dec_ms_cpu": round(float(np.mean(sweep_dec_ms[key])), 2),
            "coco_gt": cgt,
            "delta_map50": round(cgt["map50"] - base_sweep_gt["map50"], 4),
            "delta_map5095": round(cgt["map5095"] - base_sweep_gt["map5095"], 4),
            "operational_conf025": op,
        }
        print(
            f"  {label:<26s} | {kb.mean():5.1f} KiB | enc={np.mean(sweep_enc_ms[key]):5.1f}ms | "
            f"mAP50={cgt['map50']:.4f} ({sweep_summary[key]['delta_map50']:+.4f}) | "
            f"F1={op['micro_f1']*100:.2f}% | F_sym={op['fidelity_sym']['mean']*100:.2f}%"
        )

    payload = {
        "device": DEVICE,
        "geometry": "Uniform eval_core.py LetterBox 640 (auto=True, stride=32)",
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "full_val2017_n": len(full_ids),
        "baseline_full_gt": base_full_gt,
        "full_jpeg_master": full_summary,
        "sweep_n": len(sweep_id_list),
        "baseline_sweep_gt": base_sweep_gt,
        "codec_sweep": sweep_summary,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[DONE in {payload['elapsed_seconds']}s] Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
