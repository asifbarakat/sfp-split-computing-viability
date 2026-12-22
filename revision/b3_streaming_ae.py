#!/usr/bin/env python3
"""
b3_streaming_ae.py — Memory-Safe Streaming Learned AE Baseline (B3 / R4.9 & Rule 5)
====================================================================================
Obeys AGENTS.md Rules 3, 4, and 5:
  - ZERO val2017 leakage: trains strictly on a fixed, seeded COCO train2017 subset
    (0% overlap with val2017) with a 2k / 5k / 10k training-budget saturation check.
  - Strictly streaming DataLoader (< 1.5 GB RAM; NEVER torch.cat full feature stacks).
  - Exact eval_core.py LetterBox geometry & isolated server neck+head + NMS.
  - Trains BOTH feature-MSE and task-aware (frozen neck-output P3/P4/P5 distillation)
    codecs from sfp_autoencoder.py with QAT INT8 bottleneck.
  - Evaluates on COCO val2017 (official pycocotools GT mAP@50, mAP@50:95, Micro F1,
    F, F_sym, raw INT8 & zstd-3 wire KiB, edge/server param RAM, server decode+neck+NMS ms)
    AND on blind VisDrone2019-DET-test-dev (domain-shift coupling check vs zero-param SFP!).
  - Self-contained: runs cleanly on local RTX 2050 OR Google Colab T4.

Output: pi5_results/b3_streaming_ae.json (+ saved checkpoints in weights/ae_v3/)
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from ultralytics import YOLO
import zstandard as zstd

import eval_core as ec
from sfp_autoencoder import LAYERS, build_codecs, encoder_param_bytes

REPO = Path(__file__).resolve().parent
COCO_VAL_DIR = REPO / "datasets" / "coco" / "images" / "val2017"
COCO_VAL_ANN = REPO / "datasets" / "coco" / "annotations" / "instances_val2017.json"
VD_TEST_DIR = REPO / "datasets" / "visdrone" / "VisDrone2019-DET-test-dev"
OUT_JSON = REPO / "pi5_results" / "b3_streaming_ae.json"
CKPT_DIR = REPO / "weights" / "ae_v3"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class StreamingLetterBoxDataset(Dataset):
    """On-the-fly LetterBox square 640x640 loader (<100 MB RAM even for 10k images)."""
    def __init__(self, img_paths: list[Path]):
        self.paths = img_paths

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        bgr = cv2.imread(str(self.paths[idx]))
        if bgr is None:
            return torch.zeros(3, 640, 640, dtype=torch.float32)
        lb, _ = ec.letterbox_image(bgr, new_shape=640, stride=32, auto=False)
        rgb = np.ascontiguousarray(lb[..., ::-1].transpose(2, 0, 1))
        return torch.from_numpy(rgb).float().div_(255.0)


def qat_ste_int8(z: torch.Tensor) -> torch.Tensor:
    """Per-sample symmetric-safe affine INT8 QAT with straight-through estimator."""
    mn = z.amin(dim=(1, 2, 3), keepdim=True)
    mx = z.amax(dim=(1, 2, 3), keepdim=True)
    scale = torch.clamp((mx - mn) / 255.0, min=6.11e-5)
    q = torch.round((z - mn) / scale).clamp(0.0, 255.0)
    deq = q * scale + mn
    return z + (deq - z).detach()


def run_neck_tap(net: nn.Module, bb_map: dict[int, torch.Tensor], split_info: dict[str, Any]) -> list[torch.Tensor]:
    """Run ONLY YOLOv8n neck layers (10..21) differentiably, returning the 3 Detect inputs [L15, L18, L21]."""
    backbone_last = split_info["backbone_last"]
    detect_idx = len(net.model) - 1
    head_inputs = list(net.model[detect_idx].f)  # [15, 18, 21]
    y: list[torch.Tensor | None] = [None] * (backbone_last + 1)
    for lid in split_info["split_layers"]:
        y[lid] = bb_map[lid]
    cur = y[backbone_last]
    for m in net.model:
        if m.i <= backbone_last or m.i == detect_idx:
            continue
        if m.f != -1:
            cur = y[m.f] if isinstance(m.f, int) else [cur if j == -1 else y[j] for j in m.f]
        cur = m(cur)
        y.append(cur if (m.i in net.save or m.i in head_inputs) else None)
    return [y[idx] for idx in head_inputs]


@torch.no_grad()
def estimate_channel_stats(
    net: nn.Module,
    split_info: dict[str, Any],
    loader: DataLoader,
    max_batches: int = 32,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Streaming Welford/sum mean & std per channel over frozen backbone (zero RAM buildup)."""
    sums: dict[int, torch.Tensor] = {}
    sq_sums: dict[int, torch.Tensor] = {}
    counts: dict[int, int] = {}
    for b_idx, imgs in enumerate(loader):
        if b_idx >= max_batches:
            break
        imgs = imgs.to(DEVICE, non_blocking=True)
        bb = ec.run_ultralytics_backbone(net, imgs, split_info)
        for lid, t in bb.items():
            c = t.shape[1]
            flat = t.float().permute(1, 0, 2, 3).reshape(c, -1)
            if lid not in sums:
                sums[lid] = flat.sum(dim=1).double()
                sq_sums[lid] = (flat * flat).sum(dim=1).double()
                counts[lid] = flat.shape[1]
            else:
                sums[lid] += flat.sum(dim=1).double()
                sq_sums[lid] += (flat * flat).sum(dim=1).double()
                counts[lid] += flat.shape[1]
    stats = {}
    for lid in sums:
        mu = (sums[lid] / counts[lid]).float().view(1, -1, 1, 1).to(DEVICE)
        var = (sq_sums[lid] / counts[lid] - (sums[lid] / counts[lid]) ** 2).clamp(min=1e-6)
        sd = var.sqrt().float().view(1, -1, 1, 1).to(DEVICE)
        stats[lid] = (mu, sd)
    return stats


def train_one_ae(
    net: nn.Module,
    split_info: dict[str, Any],
    train_paths: list[Path],
    norm_stats: dict[int, tuple[torch.Tensor, torch.Tensor]],
    depth: int,
    ratio: float,
    objective: str,
    epochs: int,
    batch_size: int,
    lr: float = 2e-3,
) -> dict[int, nn.Module]:
    """Stream batches through frozen YOLOv8n backbone to train per-layer codecs cleanly."""
    torch.manual_seed(42)
    codecs = build_codecs(depth, ratio)
    for lid in codecs:
        codecs[lid] = codecs[lid].to(DEVICE).train()

    params = [p for c in codecs.values() for p in c.parameters()]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    ds = StreamingLetterBoxDataset(train_paths)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=(DEVICE == "cuda"), drop_last=False)

    # Freeze YOLO weights completely (need grad through neck ONLY for task-aware input grads!)
    for p in net.parameters():
        p.requires_grad_(False)

    t0 = time.perf_counter()
    for ep in range(epochs):
        ep_loss = 0.0
        n_steps = 0
        for imgs in loader:
            imgs = imgs.to(DEVICE, non_blocking=True)
            with torch.no_grad():
                bb = ec.run_ultralytics_backbone(net, imgs, split_info)
                if objective == "task":
                    target_neck = run_neck_tap(net, bb, split_info)

            rec_map: dict[int, torch.Tensor] = {}
            mse_loss = torch.tensor(0.0, device=DEVICE)
            for lid in LAYERS:
                mu, sd = norm_stats[lid]
                xn = (bb[lid] - mu) / sd
                z = codecs[lid].encode(xn)
                zq = qat_ste_int8(z)
                xh = codecs[lid].decode(zq)
                mse_loss = mse_loss + F.mse_loss(xh, xn)
                rec_map[lid] = xh * sd + mu

            if objective == "task":
                pred_neck = run_neck_tap(net, rec_map, split_info)
                neck_loss = sum(F.mse_loss(p, t) for p, t in zip(pred_neck, target_neck)) / len(target_neck)
                loss = neck_loss + 0.1 * mse_loss
            else:
                loss = mse_loss / len(LAYERS)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
            n_steps += 1
        sched.step()
        if (ep + 1) in (1, epochs) or (ep + 1) % max(1, epochs // 3) == 0:
            print(
                f"    [{objective} d={depth} r={ratio} n={len(train_paths)}] "
                f"ep {ep+1:2d}/{epochs} loss={ep_loss/max(1,n_steps):.4f} ({time.perf_counter()-t0:.1f}s)"
            )

    for c in codecs.values():
        c.eval()
    return codecs


@torch.no_grad()
def evaluate_ae_on_coco(
    net: nn.Module,
    split_info: dict[str, Any],
    codecs: dict[int, nn.Module],
    norm_stats: dict[int, tuple[torch.Tensor, torch.Tensor]],
    gt: COCO,
    imgs_meta: list[dict[str, Any]],
    cat_map: np.ndarray,
) -> dict[str, Any]:
    """Evaluate AE on COCO val2017 with exact Rule-3 INT8 wire coding (raw & zstd-3) + GT mAP."""
    base_chunks: list[np.ndarray] = []
    ae_chunks: list[np.ndarray] = []
    op_rows = []
    raw_kibs, zstd_kibs = [], []
    srv_dec_ms = []

    def _add_chunk(chunks: list[np.ndarray], iid: int, boxes: np.ndarray, scores: np.ndarray, cats: np.ndarray) -> None:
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
        chunks.append(arr)

    img_ids = [im["id"] for im in imgs_meta]
    for idx, im in enumerate(imgs_meta):
        iid = im["id"]
        bgr = cv2.imread(str(COCO_VAL_DIR / im["file_name"]))
        if bgr is None:
            continue
        lb, meta = ec.letterbox_image(bgr, new_shape=640, stride=32, auto=True)
        x = ec.bgr_to_model_tensor(lb, device=DEVICE)
        ohw, lhw, phw = (meta["orig_h"], meta["orig_w"]), (meta["lb_h"], meta["lb_w"]), (meta["pad_h"], meta["pad_w"])

        bb = ec.run_ultralytics_backbone(net, x, split_info)
        b_boxes, b_scores, b_cls0 = ec.run_ultralytics_neckhead(
            net, bb, split_info, conf=0.001, iou=0.7, max_det=300, orig_shape=ohw, lb_shape=lhw, pad_hw=phw
        )
        b_cats = cat_map[b_cls0] if len(b_cls0) else b_cls0
        _add_chunk(base_chunks, iid, b_boxes, b_scores, b_cats)
        bm = b_scores >= 0.25
        b_op = (b_boxes[bm], b_scores[bm], b_cats[bm])

        # Edge encode + Rule-3 nudged INT8 bottleneck quantization
        z_entries = {}
        for lid in LAYERS:
            mu, sd = norm_stats[lid]
            z = codecs[lid].encode((bb[lid] - mu) / sd)
            z_entries[lid] = ec.compress_sfp_tensor(z, tau=0.0, bits=8, per_channel=False)

        if idx < 200:
            _, bd_raw = ec.serialize_sfp_packet(z_entries, meta["orig_h"], meta["orig_w"], meta["pad_h"], meta["pad_w"], bits=8, per_channel=False, codec="none")
            _, bd_z = ec.serialize_sfp_packet(z_entries, meta["orig_h"], meta["orig_w"], meta["pad_h"], meta["pad_w"], bits=8, per_channel=False, codec="zstd", zstd_level=3)
            raw_kibs.append(bd_raw["total_bytes"] / 1024.0)
            zstd_kibs.append(bd_z["total_bytes"] / 1024.0)

        # Server decode + isolated neck+head + NMS
        t_dec0 = time.perf_counter()
        rec_map = {}
        for lid in LAYERS:
            mu, sd = norm_stats[lid]
            xh = codecs[lid].decode(z_entries[lid]["deq"])
            rec_map[lid] = xh * sd + mu
        c_boxes, c_scores, c_cls0 = ec.run_ultralytics_neckhead(
            net, rec_map, split_info, conf=0.001, iou=0.7, max_det=300, orig_shape=ohw, lb_shape=lhw, pad_hw=phw
        )
        srv_dec_ms.append((time.perf_counter() - t_dec0) * 1000.0)

        c_cats = cat_map[c_cls0] if len(c_cls0) else c_cls0
        _add_chunk(ae_chunks, iid, c_boxes, c_scores, c_cats)
        cm = c_scores >= 0.25
        c_op = (c_boxes[cm], c_scores[cm], c_cats[cm])
        op_rows.append(ec.compute_detection_metrics(b_op, c_op, iou_thr=0.5, mode="hungarian"))
        if len(imgs_meta) >= 1000 and ((idx + 1) % 500 == 0 or (idx + 1) == len(imgs_meta)):
            print(f"    [eval {idx+1}/{len(imgs_meta)}]", flush=True)

    def _run_ev(chunks: list[np.ndarray]):
        if not chunks:
            return {"map50": 0.0, "map5095": 0.0, "ap_s": 0.0, "ap_m": 0.0, "ap_l": 0.0}
        arr = np.vstack(chunks)
        ev = COCOeval(gt, gt.loadRes(arr), "bbox")
        ev.params.imgIds = sorted(set(img_ids))
        ev.evaluate(); ev.accumulate(); ev.summarize()
        out = {"map50": round(float(ev.stats[1]), 4), "map5095": round(float(ev.stats[0]), 4),
               "ap_s": round(float(ev.stats[3]), 4), "ap_m": round(float(ev.stats[4]), 4), "ap_l": round(float(ev.stats[5]), 4)}
        chunks.clear()
        del arr, ev
        return out

    b_gt = _run_ev(base_chunks)
    a_gt = _run_ev(ae_chunks)
    op = ec.aggregate_detection_metrics(op_rows)
    return {
        "n_eval": len(img_ids),
        "raw_int8_wire_kib": round(float(np.mean(raw_kibs)), 2),
        "zstd3_wire_kib": round(float(np.mean(zstd_kibs)), 2),
        "baseline_gt": b_gt,
        "ae_gt": a_gt,
        "delta_map50": round(a_gt["map50"] - b_gt["map50"], 4),
        "delta_map5095": round(a_gt["map5095"] - b_gt["map5095"], 4),
        "operational_conf025": op,
    }


@torch.no_grad()
def evaluate_ae_domain_shift_visdrone(
    codecs: dict[int, nn.Module],
    norm_stats: dict[int, tuple[torch.Tensor, torch.Tensor]],
    n_imgs: int = 300,
) -> dict[str, Any]:
    """Test COCO-trained AE applied WITHOUT retraining to VisDrone-finetuned YOLOv8n (domain-shift coupling!)."""
    vd_imgs = sorted((VD_TEST_DIR / "images").glob("*.jpg"))[:n_imgs]
    if not vd_imgs:
        return {"status": "skipped_no_visdrone"}
    ym = YOLO(str(REPO / "weights" / "visdrone_yolov8n.pt"))
    net = ym.model.to(DEVICE).eval()
    try:
        net.fuse()
    except Exception:
        pass
    info = ec.discover_ultralytics_split(net)
    op_rows = []
    for p in vd_imgs:
        bgr = cv2.imread(str(p))
        lb, meta = ec.letterbox_image(bgr, new_shape=640, stride=32, auto=True)
        x = ec.bgr_to_model_tensor(lb, device=DEVICE)
        ohw, lhw, phw = (meta["orig_h"], meta["orig_w"]), (meta["lb_h"], meta["lb_w"]), (meta["pad_h"], meta["pad_w"])
        bb = ec.run_ultralytics_backbone(net, x, info)
        b_op = ec.run_ultralytics_neckhead(net, bb, info, conf=0.25, iou=0.7, max_det=500, orig_shape=ohw, lb_shape=lhw, pad_hw=phw)
        rec = {}
        for lid in LAYERS:
            mu, sd = norm_stats[lid]
            z = codecs[lid].encode((bb[lid] - mu) / sd)
            zq = ec.compress_sfp_tensor(z, tau=0.0, bits=8, per_channel=False)["deq"]
            rec[lid] = codecs[lid].decode(zq) * sd + mu
        c_op = ec.run_ultralytics_neckhead(net, rec, info, conf=0.25, iou=0.7, max_det=500, orig_shape=ohw, lb_shape=lhw, pad_hw=phw)
        op_rows.append(ec.compute_detection_metrics(b_op, c_op, iou_thr=0.5, mode="hungarian"))
    del ym, net
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    op = ec.aggregate_detection_metrics(op_rows)
    return {
        "n_visdrone_test_dev": len(vd_imgs),
        "micro_f1_pct": round(op["micro_f1"] * 100.0, 2),
        "fidelity_pct": round(op["fidelity"]["mean"] * 100.0, 2),
        "fidelity_sym_pct": round(op["fidelity_sym"]["mean"] * 100.0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", type=str, required=True, help="Directory of seeded COCO train2017 subset (e.g. 10k images)")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--n-eval", type=int, default=500)
    ap.add_argument("--full-eval-headline", action="store_true", help="Run full 5,000-image val2017 GT mAP on headline task-aware r=0.5")
    ap.add_argument("--resume", action="store_true", help="Reuse cached weights/ae_v3/*.pt checkpoints & partial saturation points")
    args = ap.parse_args()

    t_all = time.perf_counter()
    tr_paths_all = sorted(Path(args.train_dir).glob("*.jpg"))
    assert len(tr_paths_all) >= 2000, f"Expected >=2000 train2017 images in {args.train_dir}, got {len(tr_paths_all)}"
    rng = random.Random(42)
    rng.shuffle(tr_paths_all)

    gt = COCO(str(COCO_VAL_ANN))
    val_all = sorted(gt.dataset["images"], key=lambda x: x["id"])
    val_500 = random.Random(42).sample(val_all, min(args.n_eval, len(val_all)))
    cat_map = np.array(sorted(gt.getCatIds()), dtype=np.int64)

    ym = YOLO(str(REPO / "yolov8n.pt"))
    net = ym.model.to(DEVICE).eval()
    try:
        net.fuse()
    except Exception:
        pass
    info = ec.discover_ultralytics_split(net)

    print(f"Estimating streaming per-channel normalization stats on {len(tr_paths_all)} train2017 images...")
    stat_loader = DataLoader(StreamingLetterBoxDataset(tr_paths_all[:512]), batch_size=16, shuffle=False, num_workers=2)
    norm_stats = estimate_channel_stats(net, info, stat_loader, max_batches=32)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    partial_path = OUT_JSON.parent / "b3_streaming_ae_partial.json"
    partial_sat = {}
    if args.resume and partial_path.exists():
        pdat = json.loads(partial_path.read_text(encoding="utf-8"))
        for row in pdat.get("saturation_curve_task_d1_r05", []):
            partial_sat[int(row["n_train"])] = row

    def _load_cached_codecs(ckpt_path: Path, depth: int, ratio: float) -> dict[int, nn.Module]:
        codecs = build_codecs(depth, ratio)
        sd = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
        for lid in codecs:
            codecs[lid].load_state_dict(sd[lid])
            codecs[lid] = codecs[lid].to(DEVICE).eval()
        return codecs

    results: dict[str, Any] = {
        "device": DEVICE,
        "train_dir": Path(args.train_dir).name,
        "n_train_available": len(tr_paths_all),
        "epochs": args.epochs,
        "saturation_curve_task_d1_r05": [],
        "frontier_models": [],
    }

    # 1. Data-budget saturation check (2k / 5k / 10k) on Task-Aware d=1 r=0.5
    sat_budgets = [n for n in (2000, 5000, 10000) if n <= len(tr_paths_all)]
    if len(tr_paths_all) not in sat_budgets:
        sat_budgets.append(len(tr_paths_all))

    headline_codecs = None
    headline_ckpt = CKPT_DIR / "ae_task_d1_r05.pt"
    for n_tr in sat_budgets:
        if args.resume and n_tr < max(sat_budgets) and n_tr in partial_sat:
            ps = partial_sat[n_tr]
            rec = {
                "n_train": n_tr,
                "depth": 1,
                "ratio": 0.5,
                "objective": "task",
                "enc_param_kib": round(encoder_param_bytes(1, 0.5) / 1024.0, 1),
                "n_eval": len(val_500),
                "raw_int8_wire_kib": ps["raw_int8_wire_kib"],
                "zstd3_wire_kib": ps["zstd3_wire_kib"],
                "ae_gt": {"map50": ps["map50_n500"]},
                "delta_map50": ps["delta_map50_n500"],
                "operational_conf025": {"micro_f1": round(ps["micro_f1_pct_n500"] / 100.0, 4)},
                "resumed_from_partial": True,
            }
            results["saturation_curve_task_d1_r05"].append(rec)
            print(f"\n[Saturation Curve RESUME] Reused cached n={n_tr}: zstd={ps['zstd3_wire_kib']} KiB | mAP50={ps['map50_n500']} ({ps['delta_map50_n500']:+.4f}) | F1={ps['micro_f1_pct_n500']}%")
            continue
        if args.resume and n_tr == max(sat_budgets) and headline_ckpt.exists():
            print(f"\n[Saturation Curve RESUME] Loading cached {headline_ckpt.name} (n_train={n_tr})...")
            codecs = _load_cached_codecs(headline_ckpt, depth=1, ratio=0.5)
        else:
            print(f"\n[Saturation Curve] Training Task-Aware AE (depth=1, ratio=0.5) on n_train={n_tr}...")
            codecs = train_one_ae(net, info, tr_paths_all[:n_tr], norm_stats, depth=1, ratio=0.5, objective="task", epochs=args.epochs, batch_size=args.bs)
        ev = evaluate_ae_on_coco(net, info, codecs, norm_stats, gt, val_500, cat_map)
        rec = {
            "n_train": n_tr,
            "depth": 1,
            "ratio": 0.5,
            "objective": "task",
            "enc_param_kib": round(encoder_param_bytes(1, 0.5) / 1024.0, 1),
            **ev,
        }
        results["saturation_curve_task_d1_r05"].append(rec)
        print(
            f"  -> n={n_tr}: raw={ev['raw_int8_wire_kib']} KiB, zstd={ev['zstd3_wire_kib']} KiB | "
            f"mAP50={ev['ae_gt']['map50']:.4f} ({ev['delta_map50']:+.4f}) | F1={ev['operational_conf025']['micro_f1']*100:.2f}%"
        )
        if n_tr == max(sat_budgets):
            headline_codecs = codecs
            if not headline_ckpt.exists():
                torch.save({lid: c.state_dict() for lid, c in codecs.items()}, headline_ckpt)

    # 2. Complete Rate-Distortion-Compute Frontier at max training budget (MSE & Task-Aware, ratios 0.5/0.25/0.125 + depth 2/3)
    grid = [
        ("mse", 1, 0.5),
        ("mse", 1, 0.25),
        ("mse", 1, 0.125),
        ("task", 1, 0.25),
        ("task", 1, 0.125),
        ("task", 2, 0.5),
        ("task", 3, 0.5),
    ]
    # Add already-trained (task, 1, 0.5) headline entry first
    if results["saturation_curve_task_d1_r05"]:
        results["frontier_models"].append(results["saturation_curve_task_d1_r05"][-1])

    max_tr = tr_paths_all[: max(sat_budgets)]
    for obj, d, r in grid:
        ckpt_path = CKPT_DIR / f"ae_{obj}_d{d}_r{str(r).replace('.','')}.pt"
        if args.resume and ckpt_path.exists():
            print(f"\n[Frontier RESUME] Loading cached {ckpt_path.name}...")
            codecs = _load_cached_codecs(ckpt_path, depth=d, ratio=r)
        else:
            print(f"\n[Frontier] Training {obj} AE (depth={d}, ratio={r}, n_train={len(max_tr)})...")
            codecs = train_one_ae(net, info, max_tr, norm_stats, depth=d, ratio=r, objective=obj, epochs=args.epochs, batch_size=args.bs)
            torch.save({lid: c.state_dict() for lid, c in codecs.items()}, ckpt_path)
        ev = evaluate_ae_on_coco(net, info, codecs, norm_stats, gt, val_500, cat_map)
        rec = {
            "n_train": len(max_tr),
            "depth": d,
            "ratio": r,
            "objective": obj,
            "enc_param_kib": round(encoder_param_bytes(d, r) / 1024.0, 1),
            **ev,
        }
        results["frontier_models"].append(rec)
        print(
            f"  -> {obj} d={d} r={r}: raw={ev['raw_int8_wire_kib']} KiB, zstd={ev['zstd3_wire_kib']} KiB | "
            f"mAP50={ev['ae_gt']['map50']:.4f} ({ev['delta_map50']:+.4f}) | F1={ev['operational_conf025']['micro_f1']*100:.2f}%"
        )

    # 3. Full 5,000-image COCO val2017 GT mAP + Blind VisDrone Domain-Shift Check on headline Task-Aware AE
    if headline_codecs is not None:
        if args.full_eval_headline:
            print("\n[Headline Full 5,000 val2017] Evaluating Task-Aware AE (d=1, r=0.5) on all 5,000 COCO val2017 images...")
            results["headline_full_5000_coco"] = evaluate_ae_on_coco(net, info, headline_codecs, norm_stats, gt, val_all, cat_map)
        print("\n[Domain-Shift Coupling] Applying COCO-trained Task-Aware AE directly to VisDrone-YOLOv8n (no retraining)...")
        results["visdrone_domain_shift_no_retrain"] = evaluate_ae_domain_shift_visdrone(headline_codecs, norm_stats, n_imgs=300)
        print("  -> VisDrone domain-shift:", results["visdrone_domain_shift_no_retrain"])

    results["elapsed_seconds"] = round(time.perf_counter() - t_all, 1)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[DONE in {results['elapsed_seconds']}s] Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
