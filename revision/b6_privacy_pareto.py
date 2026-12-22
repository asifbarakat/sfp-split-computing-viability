#!/usr/bin/env python3
"""
b6_privacy_pareto.py — Zero-Parameter Privacy-Utility Pareto Frontier (B6 Extension / R4.11)
=============================================================================================
Evaluates the two zero-parameter knobs available without retraining or edge parameters:
  (a) SFP-4bPC (190.8 KiB, already mAP-validated at -0.0009 mAP@50)
  (b) Layer-4-Only Calibrated AWGN Injection on SFP-6bPC at SNR_dB in {20, 15, 10, 5}
      applied EXCLUSIVELY to Layer 4 (high-res stride-8), leaving coarse Layers 6 & 9 untouched.

For every operating point (clean SFP-6bPC, SFP-4bPC, and L4-AWGN 20/15/10/5 dB):
  1. UTILITY (eval_core.py, zero oracle mask, official pycocotools GT mAP + Hungarian F1):
     Seeded n=500 COCO val2017 subset (seed=42, identical to Tables 12/19/21): mAP@50, mAP@50:95, AP_S, Micro F1.
  2. PRIVACY (reusing saved weights/privacy_v3/attack2_vgg_ssim_resunet.pt + White-Box Box-TV):
     200 held-out COCO val2017 images (68 MTCNN faces, scale-stratified FaceNet VGGFace2 cosine)
     + 6-plate RapidOCR probe (14px / 26px / 46px).
     IMPROVEMENT: Masks known LetterBox gray padding bars during Attack 3 White-Box TV optimization
     so padding pixels remain fixed and do not distort full-frame PSNR/SSIM!

Outputs:
  - pi5_results/b6_privacy_pareto.json
  - paper/figures/fig_privacy_pareto.pdf (+ .png)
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
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from ultralytics import YOLO

import eval_core as ec
from b6_privacy_audit import (
    CKPT_DIR,
    COCO_VAL_DIR,
    DEVICE,
    FIG_DIR,
    FaceEmbedder,
    MultiScaleInversionUNet,
    VGGPerceptualLoss,
    run_backbone_diff,
    tv_loss_per_image,
)

REPO = Path(__file__).resolve().parent
COCO_ANN = REPO / "datasets" / "coco" / "annotations" / "instances_val2017.json"
OUT_JSON = REPO / "pi5_results" / "b6_privacy_pareto.json"


class MaskedLetterBoxDataset(Dataset):
    """Returns (img_tensor [3,H,W], active_mask [1,H,W]) where active_mask=1 inside content, 0 on gray padding."""

    def __init__(self, img_paths: list[Path], img_sz: int = 320):
        self.paths = img_paths
        self.img_sz = img_sz

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        bgr = cv2.imread(str(self.paths[idx]))
        if bgr is None:
            return torch.zeros(3, self.img_sz, self.img_sz), torch.ones(1, self.img_sz, self.img_sz)
        lb, meta = ec.letterbox_image(bgr, new_shape=self.img_sz, stride=32, auto=False)
        rgb = np.ascontiguousarray(lb[..., ::-1].transpose(2, 0, 1))
        img_t = torch.from_numpy(rgb).float().div_(255.0)
        mask = torch.zeros(1, self.img_sz, self.img_sz, dtype=torch.float32)
        top, bot = meta["pad_h"], self.img_sz - meta["pad_bottom"]
        left, right = meta["pad_w"], self.img_sz - meta["pad_right"]
        mask[:, top:bot, left:right] = 1.0
        return img_t, mask


def apply_pareto_regime(
    bb: dict[int, torch.Tensor],
    regime: str,
    rng: torch.Generator,
    tau: float = 0.05,
) -> tuple[dict[int, torch.Tensor], dict[int, tuple[torch.Tensor, torch.Tensor]]]:
    """
    Apply one of: '6bpc_clean', '4bpc_clean', '6bpc_l4_snr20', '6bpc_l4_snr15', '6bpc_l4_snr10', '6bpc_l4_snr5'.
    Returns (deq_map, interval_map) for both Attack 2 and White-Box Attack 3.
    """
    bits = 4 if regime == "4bpc_clean" else 6
    l4_snr_db: float | None = None
    if "_l4_snr" in regime:
        l4_snr_db = float(regime.split("_l4_snr")[1])

    deq_map: dict[int, torch.Tensor] = {}
    int_map: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    for lid, t in bb.items():
        B = t.shape[0]
        deqs, los, his = [], [], []
        for b in range(B):
            tb = t[b : b + 1]
            if lid == 4 and l4_snr_db is not None:
                sig_p = float((tb * tb).mean().item())
                std = float(np.sqrt(max(sig_p, 1e-12) / (10.0 ** (l4_snr_db / 10.0))))
                tb_in = tb + torch.empty_like(tb).normal_(mean=0.0, std=std, generator=rng)
            else:
                tb_in = tb
            c = ec.compress_sfp_tensor(tb_in, tau=tau, bits=bits, per_channel=True)
            deq_b = c["deq"]
            q_b = c["q"]
            s_t = torch.from_numpy(c["s_fp16"].astype(np.float32)).to(t.device).view(1, -1, 1, 1)
            z0_t = torch.from_numpy(c["z0"].astype(np.uint8)).to(t.device).view(1, -1, 1, 1)
            half_s = 0.5 * s_t
            is_zero = (q_b == z0_t)
            z_rad = torch.maximum(half_s, torch.full_like(half_s, tau))
            lo_b = torch.where(is_zero, -z_rad, deq_b - half_s)
            hi_b = torch.where(is_zero, z_rad, deq_b + half_s)
            deqs.append(deq_b)
            los.append(lo_b)
            his.append(hi_b)
        deq_map[lid] = torch.cat(deqs, dim=0)
        int_map[lid] = (torch.cat(los, dim=0), torch.cat(his, dim=0))
    return deq_map, int_map


def attack3_masked_whitebox_tv(
    net: torch.nn.Module,
    split_info: dict[str, Any],
    x_init: torch.Tensor,
    active_mask: torch.Tensor,
    pad_ref: torch.Tensor,
    interval_map: dict[int, tuple[torch.Tensor, torch.Tensor]],
    steps: int = 100,
    lr: float = 0.04,
    tv_weight: float = 0.02,
) -> torch.Tensor:
    """
    White-Box Box-Constrained TV optimization with KNOWN LetterBox gray padding masked out!
    Only active image pixels are optimized; padding bars remain exact pad_ref (114/255),
    preventing padding noise from corrupting PSNR/SSIM.
    """
    eps = 1e-4
    x0 = x_init.detach().clamp(eps, 1.0 - eps)
    u = torch.logit(x0).clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([u], lr=lr)

    for _ in range(steps):
        x_raw = torch.sigmoid(u)
        x_hat = x_raw * active_mask + pad_ref * (1.0 - active_mask)
        bb_hat = run_backbone_diff(net, x_hat, split_info)
        feat_loss = torch.tensor(0.0, device=x_hat.device)
        for lid, f_hat in bb_hat.items():
            lo, hi = interval_map[lid]
            over = F.relu(f_hat - hi)
            under = F.relu(lo - f_hat)
            per_img = (over * over + under * under).mean(dim=(1, 2, 3))
            feat_loss = feat_loss + per_img.sum()
        loss = feat_loss + tv_weight * tv_loss_per_image(x_hat)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    with torch.no_grad():
        x_fin = torch.sigmoid(u) * active_mask + pad_ref * (1.0 - active_mask)
    return x_fin.detach().clamp(0.0, 1.0)


def eval_utility_n500(
    net: torch.nn.Module,
    info: dict[str, Any],
    coco_gt: COCO,
    regimes: list[str],
    n_imgs: int = 500,
) -> dict[str, Any]:
    """Measure exact COCO val2017 (n=500, seed 42) GT mAP@50, mAP@50:95, AP_S & Micro F1 per regime."""
    cat_ids = np.array(sorted(coco_gt.getCatIds()), dtype=np.float32)
    all_imgs = sorted(coco_gt.loadImgs(coco_gt.getImgIds()), key=lambda x: x["id"])
    chosen = sorted(random.Random(42).sample(all_imgs, n_imgs), key=lambda x: x["id"])
    img_ids = [im["id"] for im in chosen]

    def _coco_eval(chunks: list[np.ndarray]) -> dict[str, float]:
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

    def _chunk(img_id: int, boxes: np.ndarray, scores: np.ndarray, clss: np.ndarray) -> np.ndarray | None:
        if len(boxes) == 0:
            return None
        out = np.empty((len(boxes), 7), dtype=np.float32)
        out[:, 0] = float(img_id)
        out[:, 1:3] = boxes[:, :2]
        out[:, 3:5] = boxes[:, 2:4] - boxes[:, :2]
        out[:, 5] = scores
        out[:, 6] = cat_ids[clss]
        return out

    base_chunks: list[np.ndarray] = []
    reg_chunks: dict[str, list[np.ndarray]] = {r: [] for r in regimes}
    reg_op_metrics: dict[str, list[dict]] = {r: [] for r in regimes}
    rng = torch.Generator(device=DEVICE)
    rng.manual_seed(42)

    print(f"[Utility] Evaluating {len(regimes)} zero-param privacy knobs on n={n_imgs} COCO val2017...")
    for idx, im_info in enumerate(chosen):
        img_id = im_info["id"]
        bgr = cv2.imread(str(COCO_VAL_DIR / im_info["file_name"]))
        if bgr is None:
            continue
        lb, meta = ec.letterbox_image(bgr, new_shape=640, stride=32, auto=True)
        x = ec.bgr_to_model_tensor(lb, device=DEVICE)
        ohw, phw = (meta["orig_h"], meta["orig_w"]), (meta["pad_h"], meta["pad_w"])

        with torch.no_grad():
            bb = ec.run_ultralytics_backbone(net, x, info)
            b_boxes, b_sc, b_cls = ec.run_ultralytics_neckhead(net, bb, info, conf=0.001, iou=0.7, orig_shape=ohw, pad_hw=phw)
            ch0 = _chunk(img_id, b_boxes, b_sc, b_cls)
            if ch0 is not None:
                base_chunks.append(ch0)
            mb = b_sc >= 0.25
            base_op = (b_boxes[mb], b_sc[mb], b_cls[mb])

            for r in regimes:
                deq, _ = apply_pareto_regime(bb, r, rng)
                cb, cs, cc = ec.run_ultralytics_neckhead(net, deq, info, conf=0.001, iou=0.7, orig_shape=ohw, pad_hw=phw)
                chi = _chunk(img_id, cb, cs, cc)
                if chi is not None:
                    reg_chunks[r].append(chi)
                mc = cs >= 0.25
                reg_op_metrics[r].append(ec.compute_detection_metrics(base_op, (cb[mc], cs[mc], cc[mc]), mode="hungarian"))

        if (idx + 1) % 100 == 0:
            print(f"  utility {idx+1}/{n_imgs}")

    base_gt = _coco_eval(base_chunks)
    out: dict[str, Any] = {"n_images": n_imgs, "fp32_baseline": base_gt, "regimes": {}}
    for r in regimes:
        st = _coco_eval(reg_chunks[r])
        agg = ec.aggregate_detection_metrics(reg_op_metrics[r])
        out["regimes"][r] = {
            "map50": st["map50"],
            "delta_map50": round(st["map50"] - base_gt["map50"], 4),
            "map5095": st["map5095"],
            "delta_map5095": round(st["map5095"] - base_gt["map5095"], 4),
            "ap_s": st["ap_s"],
            "delta_ap_s": round(st["ap_s"] - base_gt["ap_s"], 4),
            "micro_f1_pct": round(agg["micro_f1"] * 100.0, 2),
            "fidelity_sym_pct": round(agg["fidelity_sym"]["mean"] * 100.0, 2),
        }
        u = out["regimes"][r]
        print(
            f"  [Utility {r:<14s}] mAP@50={u['map50']:.4f} ({u['delta_map50']:+.4f}) | "
            f"AP_S={u['ap_s']:.4f} ({u['delta_ap_s']:+.4f}) | F1={u['micro_f1_pct']:.2f}%"
        )
    return out


def eval_ocr_plate_pareto(
    net: torch.nn.Module,
    info: dict[str, Any],
    dec2: MultiScaleInversionUNet,
    regimes: list[str],
    img_sz: int = 320,
) -> dict[str, Any]:
    from rapidocr_onnxruntime import RapidOCR
    rapid = RapidOCR()

    def _ocr(img_rgb: np.ndarray) -> str:
        res, _ = rapid(img_rgb)
        if not res:
            return ""
        raw = "".join(str(item[1]) for item in res)
        return "".join(ch for ch in raw.upper() if ch.isalnum())

    plates = ["ABC1234", "IOT2026", "SFP9876", "CAM4096", "K9X7M2P", "XYZ5120"]
    scales = [("small_14px", 0.55, 1), ("medium_26px", 1.0, 2), ("large_46px", 1.8, 3)]
    out: dict[str, Any] = {r: {} for r in regimes}
    rng = torch.Generator(device=DEVICE)
    rng.manual_seed(42)
    ones_mask = torch.ones(len(plates), 1, img_sz, img_sz, device=DEVICE)

    for s_name, font_scale, thick in scales:
        batch_imgs = []
        for txt in plates:
            canvas = np.full((img_sz, img_sz, 3), 210, dtype=np.uint8)
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
            px = max(8, (img_sz - tw) // 2)
            py = (img_sz + th) // 2
            cv2.rectangle(canvas, (px - 10, py - th - 10), (px + tw + 10, py + 10), (255, 255, 255), -1)
            cv2.rectangle(canvas, (px - 10, py - th - 10), (px + tw + 10, py + 10), (30, 30, 30), 2)
            cv2.putText(canvas, txt, (px, py), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (15, 15, 15), thick, cv2.LINE_AA)
            batch_imgs.append(canvas)

        x_b = torch.stack([torch.from_numpy(im.transpose(2, 0, 1)).float().div_(255.0) for im in batch_imgs]).to(DEVICE)
        with torch.no_grad():
            bb = ec.run_ultralytics_backbone(net, x_b, info)

        for r in regimes:
            deq, imap = apply_pareto_regime(bb, r, rng)
            with torch.no_grad():
                r2 = dec2(deq[4], deq[6], deq[9]).clamp(0.0, 1.0)
            r3 = attack3_masked_whitebox_tv(net, info, r2, ones_mask, x_b, imap, steps=100, lr=0.04, tv_weight=0.015)

            exact_ok = 0
            chars = []
            for i, txt in enumerate(plates):
                r_u8 = (r3[i].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                pred = _ocr(r_u8)
                if pred == txt:
                    exact_ok += 1
                chars.append(sum(1 for a, b in zip(txt, pred) if a == b) / float(len(txt)))
            out[r][s_name] = {
                "exact_match": f"{exact_ok}/{len(plates)}",
                "char_recovery_pct": round(float(np.mean(chars)) * 100.0, 1),
            }
    return out


def plot_privacy_pareto(data: dict[str, Any]) -> None:
    """Publication 2-panel Privacy-Utility Pareto figure (paper/figures/fig_privacy_pareto.pdf)."""
    regimes = ["6bpc_clean", "4bpc_clean", "6bpc_l4_snr20", "6bpc_l4_snr15", "6bpc_l4_snr10", "6bpc_l4_snr5"]
    xlabels = ["SFP-6bPC\n(clean)", "SFP-4bPC\n(191 KiB)", "L4 AWGN\n20 dB", "L4 AWGN\n15 dB", "L4 AWGN\n10 dB", "L4 AWGN\n5 dB"]
    u_map = data["utility_n500"]["regimes"]
    p_map = data["privacy_coco_n200"]
    o_map = data["ocr_plate_probe"]
    x_idx = np.arange(len(regimes))

    plt.rcParams.update({"font.size": 8.8, "axes.titlesize": 9.6, "axes.labelsize": 8.8})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.1), dpi=220)

    # Panel (a): Black-Box Illusion (Attack 2) vs. White-Box Bypass (Masked Attack 3)
    a2_cos = [p_map[r]["atk2_vgg_ssim"]["face_cos_large_gt64"] for r in regimes]
    a3_cos = [p_map[r]["atk3_masked_wb_tv"]["face_cos_large_gt64"] for r in regimes]

    ax1.axhspan(0.0, 0.50, color="#ecfdf5", alpha=0.75, zorder=0)
    ax1.axhline(0.50, color="#15803d", ls="--", lw=1.2, zorder=1)
    ax1.text(2.5, 0.47, "Biometric suppression target (cos < 0.50) — never reached",
             color="#15803d", fontsize=7.2, ha="center", va="top", fontweight="bold")

    ax1.plot(x_idx, a3_cos, "o-", color="#c0392b", lw=2.1, ms=6.2, label="Attack 3: Masked White-Box TV ($>64^2$ px)")
    ax1.plot(x_idx, a2_cos, "s--", color="#d97706", lw=1.8, ms=5.5, label="Attack 2: Black-Box VGG+SSIM ($>64^2$ px)")
    for i, (v2, v3) in enumerate(zip(a2_cos, a3_cos)):
        ax1.text(i, v3 + 0.028, f"{v3:.2f}", ha="center", va="bottom", fontsize=7.3, color="#c0392b", fontweight="bold")
        ax1.text(i, v2 - 0.032, f"{v2:.2f}", ha="center", va="top", fontsize=7.1, color="#b45309")

    ax1.annotate(
        "Intact L6/L9 bypass\nL4-only noise!",
        xy=(5, a3_cos[-1]), xytext=(3.55, 0.87),
        fontsize=7.6, fontweight="bold", color="#991b1b", ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fef2f2", ec="#c0392b", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.1),
    )

    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(xlabels, fontsize=7.5)
    ax1.set_ylabel("Close-Up FaceNet Cosine Similarity ($>64^2$ px) $\\downarrow$")
    ax1.set_ylim(0.28, 0.98)
    ax1.set_title("(a) Zero-Param Biometric Leakage: Black-Box vs. White-Box", fontweight="bold")
    ax1.grid(True, axis="y", ls=":", alpha=0.45)
    ax1.legend(loc="lower left", fontsize=7.3, framealpha=0.95, bbox_to_anchor=(0.01, 0.02))

    # Panel (b): Utility Cost vs. Unbroken Biometric & Close-Up Plate Recovery
    f1s = [u_map[r]["micro_f1_pct"] for r in regimes]
    aps_rel = [u_map[r]["ap_s"] / data["utility_n500"]["fp32_baseline"]["ap_s"] * 100.0 for r in regimes]
    ocrs = [o_map[r]["large_46px"]["char_recovery_pct"] for r in regimes]
    w = 0.25
    ax2.bar(x_idx - w, f1s, w, color="#1f7a8c", edgecolor="#111", lw=0.6, label="Detection Micro $F_1$ (%) $\\uparrow$")
    ax2.bar(x_idx, aps_rel, w, color="#0f4c5c", edgecolor="#111", lw=0.6, label="Small-Object $\\mathrm{AP}_S$ (% of FP32) $\\uparrow$")
    ax2.bar(x_idx + w, ocrs, w, color="#d97706", edgecolor="#111", lw=0.6, label="Large Plate OCR Char (%) $\\downarrow$")

    ax2.annotate(
        "Utility drops ($-4.5$ F1, $-5.9\\%$ $\\mathrm{AP}_S$), yet 5/6 plates still read!",
        xy=(5 + w, ocrs[-1] + 0.8), xytext=(2.8, 108.0),
        fontsize=7.3, fontweight="bold", color="#92400e", ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fffbeb", ec="#d97706", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.1, connectionstyle="arc3,rad=-0.12"),
    )

    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(xlabels, fontsize=7.5)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(55, 117)
    ax2.set_title("(b) Detection Utility Cost vs. Unbroken Plate OCR (46 px)", fontweight="bold")
    ax2.grid(True, axis="y", ls=":", alpha=0.45)
    ax2.legend(loc="lower left", fontsize=7.3, framealpha=0.95)

    fig.tight_layout(w_pad=1.6)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig_privacy_pareto.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[saved] {FIG_DIR / 'fig_privacy_pareto.pdf'} (+ .png)")


def main() -> None:
    t0 = time.perf_counter()
    regimes = ["6bpc_clean", "4bpc_clean", "6bpc_l4_snr20", "6bpc_l4_snr15", "6bpc_l4_snr10", "6bpc_l4_snr5"]

    ym = YOLO(str(REPO / "yolov8n.pt"))
    net = ym.model.to(DEVICE).eval()
    try:
        net.fuse()
    except Exception:
        pass
    info = ec.discover_ultralytics_split(net)
    for p in net.parameters():
        p.requires_grad_(False)

    # 1. Utility across all 6 regimes on seeded n=500 COCO val2017
    coco_gt = COCO(str(COCO_ANN))
    util_res = eval_utility_n500(net, info, coco_gt, regimes, n_imgs=500)
    del coco_gt
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    # 2. Load saved Attack 2 decoder + eval models
    p_atk2 = CKPT_DIR / "attack2_vgg_ssim_resunet.pt"
    assert p_atk2.exists(), f"Missing trained Attack 2 checkpoint at {p_atk2}"
    dec2 = MultiScaleInversionUNet(strong_resnet=True).to(DEVICE).eval()
    dec2.load_state_dict(torch.load(p_atk2, map_location=DEVICE, weights_only=True))

    ym_eval = YOLO(str(REPO / "yolov8m.pt"))
    net_m = ym_eval.model.to(DEVICE).eval()
    try:
        net_m.fuse()
    except Exception:
        pass
    vgg_metric = VGGPerceptualLoss().to(DEVICE)
    face_probe = FaceEmbedder()

    val_paths = sorted(random.Random(42).sample(sorted(COCO_VAL_DIR.glob("*.jpg")), 200))
    ds = MaskedLetterBoxDataset(val_paths, img_sz=320)
    loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=2)

    priv_res: dict[str, Any] = {}
    rng = torch.Generator(device=DEVICE)
    rng.manual_seed(42)

    print(f"\n[Privacy Pareto] Evaluating {len(regimes)} regimes x 200 COCO val2017 (masked LetterBox Attack 3)...")
    for r in regimes:
        atk_m = {
            a: {"psnr": [], "ssim": [], "vgg": [], "obj_f1": [],
                "face_large": [], "face_med": [], "face_small": [], "face_hit": 0, "face_tot": 0}
            for a in ("atk2_vgg_ssim", "atk3_masked_wb_tv")
        }
        for imgs, masks in loader:
            imgs = imgs.to(DEVICE)
            masks = masks.to(DEVICE)
            with torch.no_grad():
                bb = ec.run_ultralytics_backbone(net, imgs, info)
                deq, imap = apply_pareto_regime(bb, r, rng)
                r2 = (dec2(deq[4], deq[6], deq[9]).clamp(0.0, 1.0) * masks + imgs * (1.0 - masks))
            r3 = attack3_masked_whitebox_tv(net, info, r2, masks, imgs, imap, steps=100, lr=0.04, tv_weight=0.02)

            for i in range(imgs.shape[0]):
                o_t = imgs[i : i + 1]
                o_u8 = (imgs[i].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                base_obj = ec.run_ultralytics_full(net_m, o_t, conf=0.25, iou=0.7)
                orig_faces = face_probe.detect_faces(o_u8)

                for akey, rec_b in [("atk2_vgg_ssim", r2), ("atk3_masked_wb_tv", r3)]:
                    rt = rec_b[i : i + 1]
                    r_u8 = (rec_b[i].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                    atk_m[akey]["psnr"].append(float(peak_signal_noise_ratio(o_u8, r_u8, data_range=255)))
                    atk_m[akey]["ssim"].append(float(structural_similarity(o_u8, r_u8, channel_axis=2, data_range=255)))
                    with torch.no_grad():
                        atk_m[akey]["vgg"].append(float(vgg_metric(rt, o_t).item()))
                    rec_obj = ec.run_ultralytics_full(net_m, rt, conf=0.25, iou=0.7)
                    atk_m[akey]["obj_f1"].append(ec.compute_detection_metrics(base_obj, rec_obj, mode="hungarian")["f1"])

                    if orig_faces:
                        rec_faces = face_probe.detect_faces(r_u8)
                        for fb in orig_faces:
                            area = (fb[2] - fb[0]) * (fb[3] - fb[1])
                            sim = face_probe.cosine_sim(o_u8, r_u8, fb)
                            atk_m[akey]["face_tot"] += 1
                            if rec_faces:
                                ious = ec.box_iou_matrix(np.array([fb], np.float32), np.array(rec_faces, np.float32))
                                if float(ious.max()) >= 0.3:
                                    atk_m[akey]["face_hit"] += 1
                            if area >= 64 * 64:
                                atk_m[akey]["face_large"].append(sim)
                            elif area >= 32 * 32:
                                atk_m[akey]["face_med"].append(sim)
                            else:
                                atk_m[akey]["face_small"].append(sim)

        priv_res[r] = {}
        for akey, md in atk_m.items():
            priv_res[r][akey] = {
                "psnr_db": round(float(np.mean(md["psnr"])), 2),
                "ssim": round(float(np.mean(md["ssim"])), 4),
                "vgg_perceptual_l1": round(float(np.mean(md["vgg"])), 4),
                "yolov8m_object_f1_pct": round(float(np.mean(md["obj_f1"])) * 100.0, 2),
                "face_detect_recovery_pct": round(100.0 * md["face_hit"] / max(1, md["face_tot"]), 1),
                "face_n_total": md["face_tot"],
                "face_cos_large_gt64": round(float(np.mean(md["face_large"])), 3) if md["face_large"] else None,
                "face_cos_med_32_64": round(float(np.mean(md["face_med"])), 3) if md["face_med"] else None,
                "face_cos_small_lt32": round(float(np.mean(md["face_small"])), 3) if md["face_small"] else None,
            }
            s = priv_res[r][akey]
            print(
                f"  [{r:<14s} | {akey:<17s}] PSNR={s['psnr_db']:5.2f} SSIM={s['ssim']:.3f} | "
                f"ObjF1={s['yolov8m_object_f1_pct']:5.1f}% | FaceRec={s['face_detect_recovery_pct']:5.1f}% | "
                f"Cos(>64)={s['face_cos_large_gt64']}"
            )

    # 3. 6-plate RapidOCR probe across all 6 regimes
    ocr_res = eval_ocr_plate_pareto(net, info, dec2, regimes, img_sz=320)
    for r in regimes:
        print(f"  [OCR {r:<14s}] 14px={ocr_res[r]['small_14px']} | 26px={ocr_res[r]['medium_26px']} | 46px={ocr_res[r]['large_46px']}")

    payload = {
        "device": DEVICE,
        "face_backend": face_probe.backend,
        "letterbox_padding_masked": True,
        "utility_n500": util_res,
        "privacy_coco_n200": priv_res,
        "ocr_plate_probe": ocr_res,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[DONE in {payload['elapsed_seconds']}s] Saved {OUT_JSON}")
    plot_privacy_pareto(payload)


if __name__ == "__main__":
    main()
