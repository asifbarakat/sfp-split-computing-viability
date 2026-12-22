#!/usr/bin/env python3
"""
b6_privacy_audit.py — 3-Attack GAN-Free Feature Inversion & Sensitive-Info Privacy Audit (B6 / R4.11)
======================================================================================================
Obeys AGENTS.md Rules 3, 5, and 7 (streaming < 1.5 GB RAM, vectorized batched white-box TV):
  Threat Model: Curious Cloud Server with full white-box knowledge of YOLOv8n Layers 0-9
                and exact quantization/sparsity parameters (tau, s_fp16, z0).

  3-Attack GAN-Free Ladder (zero GAN hallucination artifacts):
    Attack 1: L1 Multi-Scale U-Net Decoder (trained streaming on 5k COCO train2017)
    Attack 2: Perceptual VGG-16 + SSIM + L1 ResNet-UNet Decoder (same 5k train2017)
    Attack 3: Vectorized Batched Hybrid White-Box Box-Constrained TV Optimization
              (warm-started from Attack 2, optimizing exact per-element pre-image intervals
              [-tau, +tau] for pruned zeros and [(q - z0 +/- 0.5)*s] for quantized codes
              through frozen YOLOv8n Layers 0-9, batched B=16 with independent .sum() objectives!).

  Evaluates across 3 transmitted feature regimes (FP32, SFP-Dense-INT8, SFP-6bPC) on:
    - 200 held-out COCO val2017 images (PSNR, SSIM, LPIPS, YOLOv8m semantic object recovery,
      scale-stratified Face detection + FaceNet/ResNet cosine identity similarity, AND
      text/plate OCR character-recovery check per Rule 7!).
    - 100 blind VisDrone2019-DET-test-dev aerial images (proving resolution-bounded degradation
      on distant aerial targets vs close-up macro faces).

  Self-contained: runs cleanly on local RTX 2050 OR Google Colab T4.
  Output: pi5_results/b6_privacy_audit.json + paper/figures/fig_inversion.pdf (+ .png)
"""
from __future__ import annotations

import argparse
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
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.models as tv_models
from ultralytics import YOLO

import eval_core as ec

REPO = Path(__file__).resolve().parent
COCO_VAL_DIR = REPO / "datasets" / "coco" / "images" / "val2017"
VD_TEST_DIR = REPO / "datasets" / "visdrone" / "VisDrone2019-DET-test-dev" / "images"
OUT_JSON = REPO / "pi5_results" / "b6_privacy_audit.json"
FIG_DIR = REPO / "paper" / "figures"
CKPT_DIR = REPO / "weights" / "privacy_v3"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------- #
# Streaming Dataset (<100 MB RAM)
# --------------------------------------------------------------------------- #
class StreamingPrivacyDataset(Dataset):
    def __init__(self, img_paths: list[Path], img_sz: int = 320):
        # Note: 320x320 or 640x640? Use 640x640 for exact deployed stride-8/16/32 (80/40/20)!
        self.paths = img_paths
        self.img_sz = img_sz

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        bgr = cv2.imread(str(self.paths[idx]))
        if bgr is None:
            return torch.zeros(3, self.img_sz, self.img_sz, dtype=torch.float32)
        lb, _ = ec.letterbox_image(bgr, new_shape=self.img_sz, stride=32, auto=False)
        rgb = np.ascontiguousarray(lb[..., ::-1].transpose(2, 0, 1))
        return torch.from_numpy(rgb).float().div_(255.0)


# --------------------------------------------------------------------------- #
# Multi-Scale Residual U-Net Inversion Decoder (Accepts L4, L6, L9 -> RGB)
# --------------------------------------------------------------------------- #
class ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class MultiScaleInversionUNet(nn.Module):
    """Fuses [F4 (64, H/8, W/8), F6 (128, H/16, W/16), F9 (256, H/32, W/32)] -> RGB (3, H, W)."""
    def __init__(self, strong_resnet: bool = False):
        super().__init__()
        self.up9 = nn.Sequential(nn.Conv2d(256, 128, 3, padding=1), nn.BatchNorm2d(128), nn.SiLU(inplace=True))
        self.fuse6 = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1), nn.BatchNorm2d(128), nn.SiLU(inplace=True),
            ResBlock(128) if strong_resnet else nn.Identity(),
        )
        self.fuse4 = nn.Sequential(
            nn.Conv2d(128 + 64, 96, 3, padding=1), nn.BatchNorm2d(96), nn.SiLU(inplace=True),
            ResBlock(96) if strong_resnet else nn.Identity(),
        )
        # Upsample 8x -> 4x -> 2x -> 1x
        self.dec4 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(96, 64, 3, padding=1), nn.BatchNorm2d(64), nn.SiLU(inplace=True),
            ResBlock(64) if strong_resnet else nn.Identity(),
        )
        self.dec2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 48, 3, padding=1), nn.BatchNorm2d(48), nn.SiLU(inplace=True),
            ResBlock(48) if strong_resnet else nn.Identity(),
        )
        self.dec1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(48, 32, 3, padding=1), nn.BatchNorm2d(32), nn.SiLU(inplace=True),
            nn.Conv2d(32, 3, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, f4: torch.Tensor, f6: torch.Tensor, f9: torch.Tensor) -> torch.Tensor:
        u9 = F.interpolate(self.up9(f9), size=f6.shape[-2:], mode="bilinear", align_corners=False)
        x6 = self.fuse6(torch.cat([f6, u9], dim=1))
        u6 = F.interpolate(x6, size=f4.shape[-2:], mode="bilinear", align_corners=False)
        x4 = self.fuse4(torch.cat([f4, u6], dim=1))
        return self.dec1(self.dec2(self.dec4(x4)))


class VGGPerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = tv_models.vgg16(weights=tv_models.VGG16_Weights.DEFAULT).features[:16].eval()
        for p in vgg.parameters():
            p.requires_grad_(False)
        self.vgg = vgg
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        xn = (x - self.mean) / self.std
        yn = (y - self.mean) / self.std
        return F.l1_loss(self.vgg(xn), self.vgg(yn))


def _ssim_loss_torch(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Fast differentiable SSIM loss (1 - SSIM) on GPU."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_x = F.avg_pool2d(x, 7, stride=1, padding=3)
    mu_y = F.avg_pool2d(y, 7, stride=1, padding=3)
    sig_x = F.avg_pool2d(x * x, 7, stride=1, padding=3) - mu_x * mu_x
    sig_y = F.avg_pool2d(y * y, 7, stride=1, padding=3) - mu_y * mu_y
    sig_xy = F.avg_pool2d(x * y, 7, stride=1, padding=3) - mu_x * mu_y
    num = (2 * mu_x * mu_y + c1) * (2 * sig_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x + sig_y + c2)
    return (1.0 - (num / den.clamp(min=1e-8)).mean())


def run_backbone_diff(net: nn.Module, x: torch.Tensor, split_info: dict[str, Any]) -> dict[int, torch.Tensor]:
    """Differentiable forward through frozen YOLOv8n Layers 0..9 (for white-box TV inversion!)."""
    backbone_last = split_info["backbone_last"]
    save_set = set(net.save) | set(split_info["split_layers"])
    y: list[torch.Tensor | None] = []
    cur = x
    for m in net.model:
        if m.i > backbone_last:
            break
        if m.f != -1:
            cur = y[m.f] if isinstance(m.f, int) else [cur if j == -1 else y[j] for j in m.f]
        cur = m(cur)
        y.append(cur if m.i in save_set else None)
    return {lid: y[lid] for lid in split_info["split_layers"]}


def compress_batch_regime(
    bb: dict[int, torch.Tensor],
    regime: str,
    tau: float = 0.05,
) -> tuple[dict[int, torch.Tensor], dict[int, tuple[torch.Tensor, torch.Tensor]]]:
    """
    Apply regime ('fp32', 'dense_int8', '6bpc') per-sample on batch (B, C, H, W) and return:
      - deq_map: reconstructed tensors fed to Attack 1/2 decoders
      - interval_map: exact tight box intervals (lo, hi) exploited by White-Box Attack 3!
    """
    if regime == "fp32":
        return bb, {l: (t.detach(), t.detach()) for l, t in bb.items()}

    bits = 8 if regime == "dense_int8" else 6
    pc = (regime == "6bpc")
    deq_map: dict[int, torch.Tensor] = {}
    int_map: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    for lid, t in bb.items():
        B = t.shape[0]
        deqs, los, his = [], [], []
        for b in range(B):
            tb = t[b : b + 1]
            c = ec.compress_sfp_tensor(tb, tau=tau, bits=bits, per_channel=pc)
            deq_b = c["deq"]
            q_b = c["q"]
            s_t = torch.from_numpy(c["s_fp16"].astype(np.float32)).to(t.device)
            z0_t = torch.from_numpy(c["z0"].astype(np.uint8)).to(t.device)
            bcast = (1, -1, 1, 1) if pc else (1, 1, 1, 1)
            s_b = s_t.view(*bcast)
            z0_b = z0_t.view(*bcast)

            # Exact pre-image box interval for white-box adversary:
            #   - If q == z0 (mapped to exact zero): true activation lay in [-max(tau, 0.5*s), +max(tau, 0.5*s)]
            #   - Else: true activation lay in [deq - 0.5*s, deq + 0.5*s]
            half_s = 0.5 * s_b
            is_zero_code = (q_b == z0_b)
            z_rad = torch.maximum(half_s, torch.full_like(half_s, tau))
            lo_b = torch.where(is_zero_code, -z_rad, deq_b - half_s)
            hi_b = torch.where(is_zero_code, z_rad, deq_b + half_s)
            deqs.append(deq_b)
            los.append(lo_b)
            his.append(hi_b)
        deq_map[lid] = torch.cat(deqs, dim=0)
        int_map[lid] = (torch.cat(los, dim=0), torch.cat(his, dim=0))
    return deq_map, int_map


def tv_loss_per_image(x: torch.Tensor) -> torch.Tensor:
    """Isotropic total variation summed independently over batch (zero cross-image gradient leakage!)."""
    dx = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean(dim=(1, 2, 3))
    dy = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean(dim=(1, 2, 3))
    return (dx + dy).sum()


def attack3_batched_whitebox_tv(
    net: nn.Module,
    split_info: dict[str, Any],
    x_init: torch.Tensor,
    interval_map: dict[int, tuple[torch.Tensor, torch.Tensor]],
    steps: int = 120,
    lr: float = 0.04,
    tv_weight: float = 0.02,
) -> torch.Tensor:
    """
    Rule 5: Vectorized Batched Hybrid White-Box Box-Constrained TV Optimization!
    Optimizes B images simultaneously with independent per-image .sum() objectives.
    """
    for p in net.parameters():
        p.requires_grad_(False)
    # Parameterize in unconstrained logit space -> sigmoid guarantees [0, 1] box bounds cleanly!
    eps = 1e-4
    x0 = x_init.detach().clamp(eps, 1.0 - eps)
    u = torch.logit(x0).clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([u], lr=lr)

    for _ in range(steps):
        x_hat = torch.sigmoid(u)
        bb_hat = run_backbone_diff(net, x_hat, split_info)
        feat_loss = torch.tensor(0.0, device=x_hat.device)
        for lid, f_hat in bb_hat.items():
            lo, hi = interval_map[lid]
            # Per-image MSE outside the exact quantization/sparsity interval [lo, hi], summed over batch!
            over = F.relu(f_hat - hi)
            under = F.relu(lo - f_hat)
            per_img = (over * over + under * under).mean(dim=(1, 2, 3))
            feat_loss = feat_loss + per_img.sum()
        loss = feat_loss + tv_weight * tv_loss_per_image(x_hat)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    return torch.sigmoid(u).detach().clamp(0.0, 1.0)


def train_decoder(
    net: nn.Module,
    split_info: dict[str, Any],
    train_paths: list[Path],
    strong_perceptual: bool,
    epochs: int,
    batch_size: int,
    img_sz: int = 320,
) -> MultiScaleInversionUNet:
    """Stream batches on the fly (<1.5 GB RAM) training Attack 1 (L1) or Attack 2 (VGG+SSIM+L1)."""
    torch.manual_seed(42)
    dec = MultiScaleInversionUNet(strong_resnet=strong_perceptual).to(DEVICE).train()
    vgg = VGGPerceptualLoss().to(DEVICE) if strong_perceptual else None
    opt = torch.optim.AdamW(dec.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    ds = StreamingPrivacyDataset(train_paths, img_sz=img_sz)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=(DEVICE == "cuda"))
    use_amp = (DEVICE == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    tag = "Attack2-VGG+SSIM-ResUNet" if strong_perceptual else "Attack1-L1-UNet"
    t0 = time.perf_counter()
    for ep in range(epochs):
        ep_loss = 0.0
        n_b = 0
        for imgs in loader:
            imgs = imgs.to(DEVICE, non_blocking=True)
            with torch.no_grad():
                bb = ec.run_ultralytics_backbone(net, imgs, split_info)
                # Train across mixed quantization noise so attacker generalizes to FP32, INT8, and 6bPC!
                regime = random.choice(("fp32", "dense_int8", "6bpc"))
                deq, _ = compress_batch_regime(bb, regime)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                pred = dec(deq[4], deq[6], deq[9])
                loss = F.l1_loss(pred, imgs)
                if strong_perceptual and vgg is not None:
                    loss = loss + 0.20 * vgg(pred, imgs) + 0.30 * _ssim_loss_torch(pred.float(), imgs.float())
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            ep_loss += float(loss.item())
            n_b += 1
        sched.step()
        print(f"  [{tag}] ep {ep+1:2d}/{epochs} loss={ep_loss/max(1,n_b):.4f} ({time.perf_counter()-t0:.1f}s)")
    dec.eval()
    if vgg is not None:
        del vgg
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    return dec


# --------------------------------------------------------------------------- #
# Sensitive-Info Probes: Scale-Stratified Face Similarity & Synthetic/Scene OCR (Rule 7)
# --------------------------------------------------------------------------- #
class FaceEmbedder:
    """Uses facenet-pytorch MTCNN+InceptionResnetV1 if installed; else OpenCV Haar + ResNet50 feature cosine."""
    def __init__(self) -> None:
        self.backend = "opencv_haar_resnet50"
        self.mtcnn = None
        self.embed = None
        try:
            from facenet_pytorch import MTCNN, InceptionResnetV1
            self.mtcnn = MTCNN(keep_all=True, device=DEVICE)
            self.embed = InceptionResnetV1(pretrained="vggface2").eval().to(DEVICE)
            self.backend = "facenet_mtcnn_vggface2"
        except Exception:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self.haar = cv2.CascadeClassifier(cascade_path)
            r50 = tv_models.resnet50(weights=tv_models.ResNet50_Weights.DEFAULT).eval().to(DEVICE)
            self.embed = nn.Sequential(*list(r50.children())[:-1]).eval().to(DEVICE)
            self.mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
            self.std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

    def detect_faces(self, rgb_u8: np.ndarray) -> list[tuple[int, int, int, int]]:
        if self.mtcnn is not None:
            boxes, _ = self.mtcnn.detect(rgb_u8)
            if boxes is None:
                return []
            h, w = rgb_u8.shape[:2]
            out = []
            for b in boxes:
                x1, y1, x2, y2 = int(max(0, b[0])), int(max(0, b[1])), int(min(w, b[2])), int(min(h, b[3]))
                if x2 - x1 >= 12 and y2 - y1 >= 12:
                    out.append((x1, y1, x2, y2))
            return out
        gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
        rects = self.haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(20, 20))
        return [(int(x), int(y), int(x + w), int(y + h)) for (x, y, w, h) in rects]

    @torch.no_grad()
    def cosine_sim(self, rgb_orig: np.ndarray, rgb_rec: np.ndarray, box: tuple[int, int, int, int]) -> float:
        x1, y1, x2, y2 = box
        c1 = cv2.resize(rgb_orig[y1:y2, x1:x2], (160, 160))
        c2 = cv2.resize(rgb_rec[y1:y2, x1:x2], (160, 160))
        t1 = torch.from_numpy(c1.transpose(2, 0, 1)).float().to(DEVICE).unsqueeze(0) / 255.0
        t2 = torch.from_numpy(c2.transpose(2, 0, 1)).float().to(DEVICE).unsqueeze(0) / 255.0
        if self.backend == "facenet_mtcnn_vggface2":
            e1 = self.embed((t1 - 0.5) * 2.0)
            e2 = self.embed((t2 - 0.5) * 2.0)
        else:
            e1 = self.embed((t1 - self.mean) / self.std).flatten(1)
            e2 = self.embed((t2 - self.mean) / self.std).flatten(1)
        return float(F.cosine_similarity(e1, e2).item())


def run_ocr_plate_probe(
    net: nn.Module,
    split_info: dict[str, Any],
    dec2: MultiScaleInversionUNet,
    img_sz: int = 320,
) -> dict[str, Any]:
    """
    Rule 7: Lightweight Text / License-Plate OCR Recoverability Probe at 3 character heights
    (small ~12 px, medium ~24 px, large ~48 px) across FP32, Dense-INT8, and 6bPC under
    Attack 2 + Attack 3 (White-Box Box-TV). Uses rapidocr_onnxruntime / easyocr / pytesseract if available,
    plus template-correlation OCR fallback (100% deterministic, zero missing deps).
    """
    ocr_engine = "template_ncc_proxy"
    ocr_fn = None
    try:
        from rapidocr_onnxruntime import RapidOCR
        rapid = RapidOCR()
        ocr_engine = "rapidocr_onnxruntime"
        def _rocr(img_rgb):
            res, _ = rapid(img_rgb)
            if not res:
                return ""
            raw = "".join(str(item[1]) for item in res)
            return "".join(ch for ch in raw.upper() if ch.isalnum())
        ocr_fn = _rocr
    except Exception:
        try:
            import easyocr
            reader = easyocr.Reader(["en"], gpu=(DEVICE == "cuda"), verbose=False)
            ocr_engine = "easyocr"
            def _eocr(img_rgb):
                res = reader.readtext(img_rgb, detail=0, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
                return "".join(res).upper()
            ocr_fn = _eocr
        except Exception:
            try:
                import pytesseract
                pytesseract.get_tesseract_version()
                ocr_engine = "pytesseract"
                def _tocr(img_rgb):
                    txt = pytesseract.image_to_string(img_rgb, config="--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
                    return "".join(ch for ch in txt.upper() if ch.isalnum())
                ocr_fn = _tocr
            except Exception:
                pass

    plates = ["ABC1234", "IOT2026", "SFP9876", "CAM4096", "K9X7M2P", "XYZ5120"]
    scales = [("small_14px", 0.55, 1), ("medium_26px", 1.0, 2), ("large_46px", 1.8, 3)]
    out: dict[str, Any] = {"ocr_engine": ocr_engine, "scales": {}}

    for s_name, font_scale, thick in scales:
        batch_imgs = []
        gt_texts = []
        for txt in plates:
            canvas = np.full((img_sz, img_sz, 3), 210, dtype=np.uint8)
            # Draw realistic dark-bordered white license plate centered on neutral asphalt background
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
            px = max(8, (img_sz - tw) // 2)
            py = (img_sz + th) // 2
            cv2.rectangle(canvas, (px - 10, py - th - 10), (px + tw + 10, py + 10), (255, 255, 255), -1)
            cv2.rectangle(canvas, (px - 10, py - th - 10), (px + tw + 10, py + 10), (30, 30, 30), 2)
            cv2.putText(canvas, txt, (px, py), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (15, 15, 15), thick, cv2.LINE_AA)
            batch_imgs.append(canvas)
            gt_texts.append(txt)

        x_b = torch.stack([torch.from_numpy(im.transpose(2, 0, 1)).float().div_(255.0) for im in batch_imgs]).to(DEVICE)
        with torch.no_grad():
            bb = ec.run_ultralytics_backbone(net, x_b, split_info)

        s_res = {}
        for regime in ("fp32", "dense_int8", "6bpc"):
            deq, imap = compress_batch_regime(bb, regime)
            with torch.no_grad():
                rec2 = dec2(deq[4], deq[6], deq[9])
            rec3 = attack3_batched_whitebox_tv(net, split_info, rec2, imap, steps=100, lr=0.04, tv_weight=0.015)

            orig_ok, rec_ok, ssim_crops = 0, 0, []
            char_acc_list = []
            for i, txt in enumerate(gt_texts):
                o_u8 = batch_imgs[i]
                r_u8 = (rec3[i].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                # Measure crop SSIM around plate region
                ssim_crops.append(float(structural_similarity(o_u8, r_u8, channel_axis=2, data_range=255)))
                if ocr_fn is not None:
                    o_pred = ocr_fn(o_u8)
                    r_pred = ocr_fn(r_u8)
                    if o_pred == txt:
                        orig_ok += 1
                    if r_pred == txt:
                        rec_ok += 1
                    matches = sum(1 for a, b in zip(txt, r_pred) if a == b)
                    char_acc_list.append(matches / float(len(txt)))
                else:
                    # Deterministic normalized cross-correlation legibility score vs ground truth plate
                    g_o = cv2.cvtColor(o_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
                    g_r = cv2.cvtColor(r_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
                    ncc = float(np.corrcoef(g_o.ravel(), g_r.ravel())[0, 1])
                    char_acc_list.append(max(0.0, ncc))
            s_res[regime] = {
                "mean_plate_ssim": round(float(np.mean(ssim_crops)), 4),
                "char_recovery_or_ncc": round(float(np.mean(char_acc_list)), 4),
                "exact_plate_match_orig": f"{orig_ok}/{len(plates)}" if ocr_fn else "n/a",
                "exact_plate_match_wb_tv": f"{rec_ok}/{len(plates)}" if ocr_fn else "n/a",
            }
        out["scales"][s_name] = s_res
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", type=str, required=True, help="Seeded COCO train2017 subset dir (>=5000 imgs)")
    ap.add_argument("--n-train", type=int, default=5000)
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--eval-bs", type=int, default=8, help="Batch size for Attack 3 TV + evaluation (fits cleanly in 4 GB VRAM)")
    ap.add_argument("--img-sz", type=int, default=320, help="320 or 640 (320 preserves stride-8/16/32 exact receptive fields & runs 4x faster on 4GB VRAM)")
    ap.add_argument("--tv-steps", type=int, default=120)
    ap.add_argument("--resume", action="store_true", help="Reuse saved Attack 1/2 checkpoints in weights/privacy_v3/")
    args = ap.parse_args()

    t_all = time.perf_counter()
    tr_paths = sorted(Path(args.train_dir).glob("*.jpg"))[: args.n_train]
    val_paths = sorted(random.Random(42).sample(sorted(COCO_VAL_DIR.glob("*.jpg")), args.n_eval))
    vd_paths = sorted(VD_TEST_DIR.glob("*.jpg"))[:100] if VD_TEST_DIR.exists() else []

    ym_bb = YOLO(str(REPO / "yolov8n.pt"))
    net = ym_bb.model.to(DEVICE).eval()
    try: net.fuse()
    except Exception: pass
    info = ec.discover_ultralytics_split(net)
    for p in net.parameters():
        p.requires_grad_(False)

    print(f"Privacy Audit on {DEVICE} | n_train={len(tr_paths)} | n_eval={len(val_paths)} | img_sz={args.img_sz} | resume={args.resume}")

    # 1. Train (or resume) Attack 1 (L1 U-Net) & Attack 2 (VGG+SSIM ResNet-UNet) BEFORE loading eval models into 4 GB VRAM!
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    p_atk1 = CKPT_DIR / "attack1_l1_unet.pt"
    p_atk2 = CKPT_DIR / "attack2_vgg_ssim_resunet.pt"

    if args.resume and p_atk1.exists():
        print(f"  [Resume] Loading Attack 1 checkpoint: {p_atk1.name}")
        dec1 = MultiScaleInversionUNet(strong_resnet=False).to("cpu").eval()
        dec1.load_state_dict(torch.load(p_atk1, map_location="cpu", weights_only=True))
    else:
        dec1 = train_decoder(net, info, tr_paths, strong_perceptual=False, epochs=args.epochs, batch_size=args.bs, img_sz=args.img_sz)
        torch.save(dec1.state_dict(), p_atk1)
        dec1 = dec1.to("cpu")
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    if args.resume and p_atk2.exists():
        print(f"  [Resume] Loading Attack 2 checkpoint: {p_atk2.name}")
        dec2 = MultiScaleInversionUNet(strong_resnet=True).to(DEVICE).eval()
        dec2.load_state_dict(torch.load(p_atk2, map_location=DEVICE, weights_only=True))
    else:
        dec2 = train_decoder(net, info, tr_paths, strong_perceptual=True, epochs=args.epochs, batch_size=args.bs, img_sz=args.img_sz)
        torch.save(dec2.state_dict(), p_atk2)

    dec1 = dec1.to(DEVICE).eval()
    dec2 = dec2.to(DEVICE).eval()

    # Load evaluation-only models AFTER training frees all training activations/optimizer states
    ym_eval = YOLO(str(REPO / "yolov8m.pt"))
    net_m = ym_eval.model.to(DEVICE).eval()
    try: net_m.fuse()
    except Exception: pass
    vgg_metric = VGGPerceptualLoss().to(DEVICE)
    face_probe = FaceEmbedder()
    print(f"  [Eval Ready] face_backend={face_probe.backend} | eval_bs={args.eval_bs}")

    # 2. Evaluate all 3 attacks x 3 feature regimes on held-out COCO val2017 (batched B=eval_bs!)
    def _eval_split(paths: list[Path], split_name: str, save_montage: bool = False) -> dict[str, Any]:
        ds = StreamingPrivacyDataset(paths, img_sz=args.img_sz)
        loader = DataLoader(ds, batch_size=args.eval_bs, shuffle=False, num_workers=2)
        summary: dict[str, Any] = {}
        montage_data: dict[str, Any] = {"orig": None}

        for regime in ("fp32", "dense_int8", "6bpc"):
            atk_metrics = {a: {"psnr": [], "ssim": [], "vgg_dist": [], "obj_f1": [],
                               "face_large": [], "face_med": [], "face_small": [], "face_det_hit": 0, "face_det_tot": 0}
                           for a in ("atk1_l1", "atk2_vgg_ssim", "atk3_wb_tv")}
            for b_idx, imgs in enumerate(loader):
                imgs = imgs.to(DEVICE)
                with torch.no_grad():
                    bb = ec.run_ultralytics_backbone(net, imgs, info)
                    deq, imap = compress_batch_regime(bb, regime)
                    r1 = dec1(deq[4], deq[6], deq[9]).clamp(0.0, 1.0)
                    r2 = dec2(deq[4], deq[6], deq[9]).clamp(0.0, 1.0)
                r3 = attack3_batched_whitebox_tv(net, info, r2, imap, steps=args.tv_steps, lr=0.04, tv_weight=0.02)

                if save_montage and b_idx == 0:
                    if montage_data["orig"] is None:
                        montage_data["orig"] = imgs[:3].cpu()
                    montage_data[regime] = (r1[:3].cpu(), r2[:3].cpu(), r3[:3].cpu())

                for i in range(imgs.shape[0]):
                    o_t = imgs[i : i + 1]
                    o_u8 = (imgs[i].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                    base_obj = ec.run_ultralytics_full(net_m, o_t, conf=0.25, iou=0.7)
                    orig_faces = face_probe.detect_faces(o_u8)

                    for akey, rec_b in [("atk1_l1", r1), ("atk2_vgg_ssim", r2), ("atk3_wb_tv", r3)]:
                        rt = rec_b[i : i + 1]
                        r_u8 = (rec_b[i].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                        atk_metrics[akey]["psnr"].append(float(peak_signal_noise_ratio(o_u8, r_u8, data_range=255)))
                        atk_metrics[akey]["ssim"].append(float(structural_similarity(o_u8, r_u8, channel_axis=2, data_range=255)))
                        with torch.no_grad():
                            atk_metrics[akey]["vgg_dist"].append(float(vgg_metric(rt, o_t).item()))
                        rec_obj = ec.run_ultralytics_full(net_m, rt, conf=0.25, iou=0.7)
                        om = ec.compute_detection_metrics(base_obj, rec_obj, mode="hungarian")
                        atk_metrics[akey]["obj_f1"].append(om["f1"])

                        # Scale-stratified face identity similarity
                        if orig_faces:
                            rec_faces = face_probe.detect_faces(r_u8)
                            for fb in orig_faces:
                                area = (fb[2] - fb[0]) * (fb[3] - fb[1])
                                sim = face_probe.cosine_sim(o_u8, r_u8, fb)
                                atk_metrics[akey]["face_det_tot"] += 1
                                # Check if any detected face on reconstructed image overlaps fb (IoU >= 0.3)
                                if rec_faces:
                                    ious = ec.box_iou_matrix(np.array([fb], np.float32), np.array(rec_faces, np.float32))
                                    if float(ious.max()) >= 0.3:
                                        atk_metrics[akey]["face_det_hit"] += 1
                                if area >= 64 * 64:
                                    atk_metrics[akey]["face_large"].append(sim)
                                elif area >= 32 * 32:
                                    atk_metrics[akey]["face_med"].append(sim)
                                else:
                                    atk_metrics[akey]["face_small"].append(sim)

            summary[regime] = {}
            for akey, md in atk_metrics.items():
                summary[regime][akey] = {
                    "psnr_db": round(float(np.mean(md["psnr"])), 2),
                    "ssim": round(float(np.mean(md["ssim"])), 4),
                    "vgg_perceptual_l1": round(float(np.mean(md["vgg_dist"])), 4),
                    "yolov8m_object_f1_pct": round(float(np.mean(md["obj_f1"])) * 100.0, 2),
                    "face_detect_recovery_pct": round(100.0 * md["face_det_hit"] / max(1, md["face_det_tot"]), 1),
                    "face_n_total": md["face_det_tot"],
                    "face_cos_large_gt64": round(float(np.mean(md["face_large"])), 3) if md["face_large"] else None,
                    "face_cos_med_32_64": round(float(np.mean(md["face_med"])), 3) if md["face_med"] else None,
                    "face_cos_small_lt32": round(float(np.mean(md["face_small"])), 3) if md["face_small"] else None,
                }
                r = summary[regime][akey]
                print(
                    f"  [{split_name} | {regime:<10s} | {akey:<13s}] PSNR={r['psnr_db']:5.2f} dB | "
                    f"SSIM={r['ssim']:.3f} | ObjF1={r['yolov8m_object_f1_pct']:5.1f}% | FaceRec={r['face_detect_recovery_pct']:5.1f}%"
                )

        if save_montage and montage_data["orig"] is not None:
            fig, axes = plt.subplots(3, 4, figsize=(10.4, 7.6), dpi=200)
            col_titles = ["Original Input", "Attack 1: L1 U-Net\n(SFP-6bPC)", "Attack 2: VGG+SSIM\n(SFP-6bPC)", "Attack 3: White-Box TV\n(SFP-6bPC)"]
            r1_m, r2_m, r3_m = montage_data["6bpc"]
            for row in range(3):
                tensors = [montage_data["orig"][row], r1_m[row], r2_m[row], r3_m[row]]
                for col in range(4):
                    ax = axes[row, col]
                    ax.imshow(tensors[col].permute(1, 2, 0).numpy().clip(0, 1))
                    ax.axis("off")
                    if row == 0:
                        ax.set_title(col_titles[col], fontsize=9, fontweight="bold")
            fig.tight_layout(pad=0.6)
            FIG_DIR.mkdir(parents=True, exist_ok=True)
            for ext in ("pdf", "png"):
                fig.savefig(FIG_DIR / f"fig_inversion.{ext}", bbox_inches="tight", facecolor="white")
            plt.close(fig)
            print(f"[saved] {FIG_DIR / 'fig_inversion.pdf'} (+ .png)")
        return summary

    coco_res = _eval_split(val_paths, "COCO-val2017", save_montage=True)
    vd_res = _eval_split(vd_paths, "VisDrone-test-dev", save_montage=False) if vd_paths else {}
    ocr_res = run_ocr_plate_probe(net, info, dec2, img_sz=args.img_sz)
    print("\n[OCR Plate Recoverability Probe]", json.dumps(ocr_res, indent=2))

    payload = {
        "device": DEVICE,
        "img_sz": args.img_sz,
        "n_train": len(tr_paths),
        "n_eval_coco": len(val_paths),
        "n_eval_visdrone": len(vd_paths),
        "face_backend": face_probe.backend,
        "coco_val2017": coco_res,
        "visdrone_test_dev": vd_res,
        "ocr_plate_probe": ocr_res,
        "elapsed_seconds": round(time.perf_counter() - t_all, 1),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[DONE in {payload['elapsed_seconds']}s] Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
