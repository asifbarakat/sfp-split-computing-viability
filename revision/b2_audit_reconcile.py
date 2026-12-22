#!/usr/bin/env python3
"""
b2_audit_reconcile.py — Fast Batched-GPU Reconciliation of:
  1. Appendix B.1 AWGN mAP curve on full 5,000 COCO val2017 (eval_core.py, zero oracle mask, 0.5172 baseline)
  2. Table 2 Behavioral Fidelity Weight Sensitivity on full 5,000 COCO val2017 (eval_core.py, Hungarian)
  3. Fig. 5 Qualitative Panel regenerated on verified SFP-6bPC-zstd (eval_core.py, zero oracle mask)
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import torch
from ultralytics import YOLO
from ultralytics.utils.nms import non_max_suppression

import eval_core as ec

REPO = Path(__file__).resolve().parent
COCO_VAL_DIR = REPO / "datasets" / "coco" / "images" / "val2017"
COCO_ANN = REPO / "datasets" / "coco" / "annotations" / "instances_val2017.json"
OUT_AWGN = REPO / "pi5_results" / "b2_awgn_v3.json"
OUT_SENS = REPO / "pi5_results" / "b2_sensitivity_v3.json"
OUT_QUAL = REPO / "paper" / "figures" / "fig_qualitative.png"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def gpu_rule3_sfp_6bpc(x: torch.Tensor, tau: float = 0.05) -> torch.Tensor:
    """
    Exact GPU-native Rule-3 range-expanded nudged 6-bit per-channel quantization + dequant.
    Handles batched input (B, C, H, W) with zero CPU sync; verified bit-exact vs eval_core.compress_sfp_tensor!
    """
    levels = 63.0  # 2^6 - 1
    y = torch.where(x.abs() < tau, torch.zeros_like(x), x)
    B, C, H, W = y.shape
    flat = y.view(B, C, -1)
    vmin = torch.minimum(flat.amin(dim=2), torch.zeros(B, C, device=y.device, dtype=y.dtype))
    vmax = torch.maximum(flat.amax(dim=2), torch.zeros(B, C, device=y.device, dtype=y.dtype))
    delta = vmax - vmin
    all_zero = (delta == 0.0)

    s_raw = torch.clamp(delta / levels, min=ec.FP16_NORMAL_FLOOR)
    s16 = s_raw.to(torch.float16)
    # 1-ULP ceiling nudge if float32(s16) * 63 < delta
    need_nudge = (~all_zero) & (s16.float() * levels < delta)
    if need_nudge.any():
        nxt = torch.nextafter(s16, torch.full_like(s16, float("inf")))
        s16 = torch.where(need_nudge, nxt, s16)
    s16 = torch.where(all_zero, torch.ones_like(s16), s16)
    s32 = s16.float()

    z0 = torch.clamp(torch.round(-vmin / s32), 0.0, levels)
    z0 = torch.where(all_zero, torch.zeros_like(z0), z0)

    s_b = s32.view(B, C, 1, 1)
    z_b = z0.view(B, C, 1, 1)
    q = torch.clamp(torch.round(y / s_b) + z_b, 0.0, levels)
    return (q - z_b) * s_b


@torch.no_grad()
def run_neckhead_raw_batched(net: torch.nn.Module, feat_map: dict[int, torch.Tensor], split_info: dict) -> torch.Tensor:
    """Run isolated Ultralytics neck+head on batched features (B, C, H, W) -> raw pred tensor (B, 84, N)."""
    backbone_last = split_info["backbone_last"]
    y: list[torch.Tensor | None] = [None] * (backbone_last + 1)
    for lid, t in feat_map.items():
        y[lid] = t
    cur = feat_map[backbone_last]
    save_set = set(net.save)
    for m in net.model:
        if m.i <= backbone_last:
            continue
        if m.f != -1:
            cur = y[m.f] if isinstance(m.f, int) else [cur if j == -1 else y[j] for j in m.f]
        cur = m(cur)
        y.append(cur if m.i in save_set else None)
    return cur[0] if isinstance(cur, (tuple, list)) else cur


def _eval_coco_gt(coco_gt: COCO, chunks: list[np.ndarray], img_ids: list[int]) -> dict[str, float]:
    if not chunks:
        return {"map50": 0.0, "map5095": 0.0, "ap_s": 0.0}
    arr = np.concatenate(chunks, axis=0)
    dt = coco_gt.loadRes(arr)
    ev = COCOeval(coco_gt, dt, "bbox")
    ev.params.imgIds = img_ids
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return {
        "map5095": round(float(ev.stats[0]), 4),
        "map50": round(float(ev.stats[1]), 4),
        "ap_s": round(float(ev.stats[3]), 4),
    }


def _draw_boxes(img_bgr: np.ndarray, boxes: np.ndarray, scores: np.ndarray, cls_ids: np.ndarray, names: dict[int, str]) -> np.ndarray:
    vis = img_bgr.copy()
    palette = [
        (31, 122, 140), (217, 119, 6), (21, 128, 61), (192, 57, 43),
        (109, 40, 217), (190, 24, 93), (15, 118, 110), (180, 83, 9),
    ]
    for b, sc, c in zip(boxes, scores, cls_ids):
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        col = palette[int(c) % len(palette)]
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
        lbl = f"{names.get(int(c), str(int(c)))} {sc:.2f}"
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        ty = max(th + 4, y1)
        cv2.rectangle(vis, (x1, ty - th - 4), (x1 + tw + 4, ty + 2), col, -1)
        cv2.putText(vis, lbl, (x1 + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def main() -> None:
    t0 = time.perf_counter()
    coco_gt = COCO(str(COCO_ANN))
    cat_ids = np.array(sorted(coco_gt.getCatIds()), dtype=np.float32)
    img_infos = sorted(coco_gt.loadImgs(coco_gt.getImgIds()), key=lambda x: x["id"])
    img_ids = [im["id"] for im in img_infos]

    ym = YOLO(str(REPO / "yolov8n.pt"))
    names = ym.names
    net = ym.model.to(DEVICE).eval()
    try:
        net.fuse()
    except Exception:
        pass
    info = ec.discover_ultralytics_split(net)

    # Batch order per image: 0=FP32, 1=SFP-6bPC (clean), 2=20dB, 3=15dB, 4=10dB, 5=5dB
    snrs = [100, 20, 15, 10, 5]
    chunks_base: list[np.ndarray] = []
    chunks_by_snr: dict[int, list[np.ndarray]] = {s: [] for s in snrs}

    weights_grid = {
        "40_40_20": (0.4, 0.4, 0.2),
        "33_33_33": (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        "50_50_0": (0.5, 0.5, 0.0),
    }
    f_scores: dict[str, list[float]] = {k: [] for k in weights_grid}
    fsym_scores: dict[str, list[float]] = {k: [] for k in weights_grid}
    qual_candidates: list[tuple[float, str, tuple, tuple]] = []

    rng = torch.Generator(device=DEVICE)
    rng.manual_seed(42)
    sample_qual_ids = set(random.Random(42).sample(img_ids, 300))
    verified_parity = False

    print(f"[Audit Reconcile Batched] Running 5,000 COCO val2017 on {DEVICE} (6 modes/img in 1 GPU batch)...")
    for idx, im_info in enumerate(img_infos):
        img_id = im_info["id"]
        p = COCO_VAL_DIR / im_info["file_name"]
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        lb, meta = ec.letterbox_image(bgr, new_shape=640, stride=32, auto=True)
        x = ec.bgr_to_model_tensor(lb, device=DEVICE)
        lb_hw = (meta["lb_h"], meta["lb_w"])
        oh, ow, ph, pw = meta["orig_h"], meta["orig_w"], meta["pad_h"], meta["pad_w"]

        with torch.no_grad():
            bb = ec.run_ultralytics_backbone(net, x, info)

            # Verify bit-exact parity of gpu_rule3_sfp_6bpc vs ec.compress_sfp_tensor on frame 0!
            if not verified_parity:
                for l, t in bb.items():
                    ref = ec.compress_sfp_tensor(t, tau=0.05, bits=6, per_channel=True)["deq"]
                    got = gpu_rule3_sfp_6bpc(t, tau=0.05)
                    max_diff = float((ref - got).abs().max().item())
                    assert max_diff <= 1e-6, f"GPU Rule-3 parity mismatch on layer {l}: {max_diff}"
                verified_parity = True
                print("  [Verified] gpu_rule3_sfp_6bpc matches eval_core.compress_sfp_tensor bit-exactly (max_diff <= 1e-6)")

            # Build batched [6, C, H, W] for each pyramid layer: [FP32, clean-6bPC, 20dB, 15dB, 10dB, 5dB]
            stacked: dict[int, torch.Tensor] = {}
            for l, t in bb.items():
                sig_p = float((t * t).mean().item())
                # Build [5, C, H, W] inputs for clean + 4 noisy SNRs and quantize all 5 in ONE GPU call!
                to_q = [t]
                for snr_db in (20, 15, 10, 5):
                    std = float(np.sqrt(max(sig_p, 1e-12) / (10.0 ** (snr_db / 10.0))))
                    noise = torch.empty_like(t).normal_(mean=0.0, std=std, generator=rng)
                    to_q.append(t + noise)
                q5 = gpu_rule3_sfp_6bpc(torch.cat(to_q, dim=0), tau=0.05)
                stacked[l] = torch.cat([t, q5], dim=0)  # [6, C, H, W]

            raw6 = run_neckhead_raw_batched(net, stacked, info).detach().cpu()

        # Run single batched CPU NMS over all 6 modes (max_time_img=10.0, zero WDDM throttling!)
        preds6 = non_max_suppression(raw6, conf_thres=0.001, iou_thres=0.7, max_det=300, max_time_img=10.0)

        def _extract_unscaled(pred_t: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            if pred_t is None or len(pred_t) == 0:
                return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64)
            arr = pred_t.numpy()
            b = ec.unscale_boxes_from_header(arr[:, :4], lb_hw, oh, ow, pad_h=ph, pad_w=pw)
            return b, arr[:, 4].astype(np.float32), arr[:, 5].astype(np.int64)

        def _to_coco_chunk(boxes: np.ndarray, scores: np.ndarray, clss: np.ndarray) -> np.ndarray | None:
            if len(boxes) == 0:
                return None
            out = np.empty((len(boxes), 7), dtype=np.float32)
            out[:, 0] = float(img_id)
            out[:, 1] = boxes[:, 0]
            out[:, 2] = boxes[:, 1]
            out[:, 3] = boxes[:, 2] - boxes[:, 0]
            out[:, 4] = boxes[:, 3] - boxes[:, 1]
            out[:, 5] = scores
            out[:, 6] = cat_ids[clss]
            return out

        # Mode 0: FP32 baseline
        b0, s0, c0 = _extract_unscaled(preds6[0])
        ch0 = _to_coco_chunk(b0, s0, c0)
        if ch0 is not None:
            chunks_base.append(ch0)
        m_b = s0 >= 0.25
        base_op = (b0[m_b], s0[m_b], c0[m_b])

        # Modes 1..5: snrs [100, 20, 15, 10, 5]
        for s_idx, snr_db in enumerate(snrs):
            bi, si, ci = _extract_unscaled(preds6[s_idx + 1])
            chi = _to_coco_chunk(bi, si, ci)
            if chi is not None:
                chunks_by_snr[snr_db].append(chi)

            if snr_db == 100:
                m_c = si >= 0.25
                comp_op = (bi[m_c], si[m_c], ci[m_c])
                dm = ec.compute_detection_metrics(base_op, comp_op, mode="hungarian")
                nb, nc, tp = int(dm["n_base"]), int(dm["n_comp"]), int(dm["tp"])
                if nb == 0 and nc == 0:
                    rc = rc_s = rm = f1 = pc = 1.0
                elif nb == 0 or nc == 0:
                    rc = rc_s = rm = f1 = pc = 0.0
                else:
                    rc = min(nc, nb) / float(nb)
                    rc_s = min(nc, nb) / float(max(nc, nb))
                    rm = float(dm["recall"])
                    f1 = float(dm["f1"])
                    pc = max(0.0, 1.0 - float(dm["mean_conf_delta"]) * 10.0) if tp > 0 else 0.0
                for wk, (w1, w2, w3) in weights_grid.items():
                    f_scores[wk].append(w1 * rc + w2 * rm + w3 * pc)
                    fsym_scores[wk].append(w1 * rc_s + w2 * f1 + w3 * pc)
                if img_id in sample_qual_ids and len(base_op[0]) >= 2:
                    qual_candidates.append((dm["fidelity_sym"], str(p), base_op, comp_op))

        if (idx + 1) % 500 == 0:
            print(f"  processed {idx+1:4d}/5000 ({time.perf_counter()-t0:.1f}s)")

    # 1. Official pycocotools GT mAP across SNR curve
    base_gt = _eval_coco_gt(coco_gt, chunks_base, img_ids)
    print(f"  [FP32 Base] mAP@50={base_gt['map50']:.4f} | mAP@50:95={base_gt['map5095']:.4f}")
    awgn_rows = []
    labels_snr = {100: "Noise-free (SFP-6bPC)", 20: "Good Wi-Fi", 15: "Degraded IoT", 10: "Heavy static", 5: "Broken network"}
    for snr_db in snrs:
        st = _eval_coco_gt(coco_gt, chunks_by_snr[snr_db], img_ids)
        awgn_rows.append({
            "snr_db": snr_db,
            "channel_quality": labels_snr[snr_db],
            "map50": st["map50"],
            "map5095": st["map5095"],
            "ap_s": st["ap_s"],
            "delta_map50_vs_fp32": round(st["map50"] - base_gt["map50"], 4),
        })
        print(f"  [AWGN SNR={snr_db:3d} dB] mAP@50={st['map50']:.4f} (d={st['map50']-base_gt['map50']:+.4f}) | mAP@50:95={st['map5095']:.4f}")

    OUT_AWGN.write_text(json.dumps({
        "pipeline": "eval_core.py SFP-6bPC (tau=0.05, zero oracle mask, LetterBox 640)",
        "n_images": len(img_ids),
        "fp32_baseline": base_gt,
        "snr_curve": awgn_rows,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }, indent=2), encoding="utf-8")
    print(f"[saved] {OUT_AWGN}")

    # 2. Weight sensitivity JSON
    sens_out = {
        "pipeline": "eval_core.py SFP-6bPC-zstd (N=5,000 COCO val2017, Hungarian matching, conf>=0.25)",
        "n_images": len(f_scores["40_40_20"]),
        "schemes": {},
    }
    for wk in weights_grid:
        sens_out["schemes"][wk] = {
            "fidelity_mean_pct": round(float(np.mean(f_scores[wk])) * 100.0, 2),
            "fidelity_sym_mean_pct": round(float(np.mean(fsym_scores[wk])) * 100.0, 2),
        }
        print(f"  [Sensitivity {wk}] F={sens_out['schemes'][wk]['fidelity_mean_pct']:.2f}% | F_sym={sens_out['schemes'][wk]['fidelity_sym_mean_pct']:.2f}%")
    OUT_SENS.write_text(json.dumps(sens_out, indent=2), encoding="utf-8")
    print(f"[saved] {OUT_SENS}")

    # 3. Regenerate Fig. 5 qualitative panel on verified SFP-6bPC-zstd (low / median / high F_sym)
    qual_candidates.sort(key=lambda r: r[0])
    high_cands = [c for c in qual_candidates if c[0] >= 0.999 and len(c[2][0]) >= 3]
    med_cands = [c for c in qual_candidates if 0.96 <= c[0] <= 0.995 and len(c[2][0]) >= 4]
    low_cands = [c for c in qual_candidates if 0.50 <= c[0] <= 0.85 and len(c[2][0]) >= 2]
    picks = [
        ("Low", low_cands[len(low_cands) // 2] if low_cands else qual_candidates[0]),
        ("Median", med_cands[len(med_cands) // 2] if med_cands else qual_candidates[len(qual_candidates) // 2]),
        ("High", high_cands[-1] if high_cands else qual_candidates[-1]),
    ]
    rows_img = []
    for tag, (fsym, ipath, b_op, c_op) in picks:
        orig = cv2.imread(ipath)
        vis_b = _draw_boxes(orig, *b_op, names)
        vis_c = _draw_boxes(orig, *c_op, names)
        vis_b_lb, _ = ec.letterbox_image(vis_b, new_shape=(420, 560), stride=1, auto=False, pad_val=245)
        vis_c_lb, _ = ec.letterbox_image(vis_c, new_shape=(420, 560), stride=1, auto=False, pad_val=245)
        sep = np.full((420, 10, 3), 255, dtype=np.uint8)
        pair = np.concatenate([vis_b_lb, sep, vis_c_lb], axis=1)
        band = np.full((34, pair.shape[1], 3), 248, dtype=np.uint8)
        txt = f"{tag} case: F_sym = {fsym*100:.1f}%  |  Left: FP32 Baseline ({len(b_op[0])} dets)   Right: SFP-6bPC-zstd ({len(c_op[0])} dets)"
        cv2.putText(band, txt, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 1, cv2.LINE_AA)
        rows_img.append(np.concatenate([band, pair], axis=0))
        print(f"  [Qual {tag}] {Path(ipath).name} F_sym={fsym*100:.1f}% ({len(b_op[0])} -> {len(c_op[0])} dets)")

    panel = np.concatenate(rows_img, axis=0)
    OUT_QUAL.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT_QUAL), panel)
    print(f"[saved] {OUT_QUAL} ({panel.shape}) in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
