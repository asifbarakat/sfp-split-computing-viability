#!/usr/bin/env python3
"""Feature-inversion check: train a U-Net to reconstruct the input from the transmitted SFP
(sparsity + INT8) and report PSNR/SSIM and Haar face counts; saves a comparison panel."""
from __future__ import annotations
import argparse, random, time
import os
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
from skimage.metrics import structural_similarity as ssim
from ultralytics import YOLO
from output_logger import ResultLogger

LAYERS = [4, 6, 9]
TAU, CONF = 0.05, 0.25
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VAL_DIR = Path(os.environ.get("COCO_VAL_DIR", "datasets/coco/images/val2017"))
FACE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def quant_dequant(t):
    zero = (t == 0); mn, mx = t.min(), t.max()
    scale = torch.clamp((mx - mn) / 255.0, min=1e-8)
    q = torch.round((t - mn) / scale).clamp(0, 255)
    deq = q * scale + mn; deq[zero] = 0.0
    return deq


def transmitted_sfp(model, ten):
    feats, hs = {}, []
    for l in LAYERS:
        def mk(L):
            def h(m, i, o): feats[L] = o.detach()
            return h
        hs.append(model.model.model[l].register_forward_hook(mk(l)))
    model(ten, verbose=False, conf=CONF)
    for h in hs: h.remove()
    out = {}
    for l in LAYERS:
        t = feats[l].float()
        t = torch.where(t.abs() < TAU, torch.zeros_like(t), t)   # sparsity
        out[l] = quant_dequant(t).cpu()                          # INT8 round trip
    return out


class InvDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        relu = nn.ReLU(inplace=True)
        self.up9 = nn.Sequential(nn.Conv2d(256, 128, 3, 1, 1), relu, nn.Upsample(scale_factor=2))
        self.f6 = nn.Sequential(nn.Conv2d(256, 128, 3, 1, 1), relu)
        self.up6 = nn.Sequential(nn.Conv2d(128, 64, 3, 1, 1), relu, nn.Upsample(scale_factor=2))
        self.f4 = nn.Sequential(nn.Conv2d(128, 64, 3, 1, 1), relu)
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2), nn.Conv2d(64, 48, 3, 1, 1), relu,
            nn.Upsample(scale_factor=2), nn.Conv2d(48, 32, 3, 1, 1), relu,
            nn.Upsample(scale_factor=2), nn.Conv2d(32, 16, 3, 1, 1), relu,
            nn.Conv2d(16, 3, 3, 1, 1), nn.Sigmoid())

    def forward(self, f4, f6, f9):
        x = self.up9(f9)                       # 128,40,40
        x = self.f6(torch.cat([x, f6], 1))     # 128,40,40
        x = self.up6(x)                        # 64,80,80
        x = self.f4(torch.cat([x, f4], 1))     # 64,80,80
        return self.up(x)                      # 3,640,640


def load_rgb(path):
    bgr = cv2.imread(path); rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (640, 640))


def faces(img_uint8):
    g = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)
    return len(FACE.detectMultiScale(g, 1.1, 4, minSize=(24, 24)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-train", type=int, default=300)
    ap.add_argument("--n-eval", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=4)
    args = ap.parse_args()
    if args.smoke:
        args.n_train, args.n_eval, args.epochs = 24, 12, 2

    random.seed(42); torch.manual_seed(42); np.random.seed(42)
    log = ResultLogger("eval_feature_inversion")
    log.log(f"device={DEVICE} n_train={args.n_train} n_eval={args.n_eval} epochs={args.epochs}")
    model = YOLO("yolov8n.pt"); model.model.to(DEVICE).eval()

    paths = sorted(str(p) for p in VAL_DIR.glob("*.jpg"))
    paths = random.Random(42).sample(paths, args.n_train + args.n_eval)
    tr, ev = paths[:args.n_train], paths[args.n_train:]

    def build(split):
        S = {l: [] for l in LAYERS}; imgs = []
        with torch.no_grad():
            for p in split:
                rgb = load_rgb(p); imgs.append(rgb)
                ten = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0).to(DEVICE) / 255.0
                sfp = transmitted_sfp(model, ten)
                for l in LAYERS: S[l].append(sfp[l])
        S = {l: torch.cat(S[l], 0) for l in LAYERS}
        Y = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float() / 255.0
        return S, Y, imgs

    log.log("extracting transmitted SFP (train/eval) ...")
    Str, Ytr, _ = build(tr)
    Sev, Yev, ev_imgs = build(ev)

    dec = InvDecoder().to(DEVICE)
    opt = torch.optim.Adam(dec.parameters(), lr=2e-3)
    n = Ytr.shape[0]
    t0 = time.time()
    for ep in range(args.epochs):
        for g in opt.param_groups:
            g["lr"] = 2e-3 * 0.5 * (1 + np.cos(np.pi * ep / args.epochs))
        idx = torch.randperm(n); tot = 0.0
        for s in range(0, n, args.bs):
            b = idx[s:s + args.bs]
            f4, f6, f9 = Str[4][b].to(DEVICE), Str[6][b].to(DEVICE), Str[9][b].to(DEVICE)
            y = Ytr[b].to(DEVICE)
            out = dec(f4, f6, f9)
            loss = nn.functional.l1_loss(out, y)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        if ep == 0 or (ep + 1) % 5 == 0:
            log.log(f"  ep{ep+1}/{args.epochs} L1={tot:.3f}")

    # evaluate
    dec.eval()
    psnrs, ssims, of, rf = [], [], 0, 0
    recons = []
    with torch.no_grad():
        for i in range(Yev.shape[0]):
            out = dec(Sev[4][i:i+1].to(DEVICE), Sev[6][i:i+1].to(DEVICE),
                      Sev[9][i:i+1].to(DEVICE))[0].cpu().permute(1, 2, 0).numpy()
            out = np.clip(out, 0, 1)
            orig = Yev[i].permute(1, 2, 0).numpy()
            mse = float(np.mean((out - orig) ** 2))
            psnrs.append(10 * np.log10(1.0 / max(mse, 1e-10)))
            ssims.append(float(ssim(orig, out, channel_axis=2, data_range=1.0)))
            of += 1 if faces(ev_imgs[i]) > 0 else 0
            rf += 1 if faces((out * 255).astype(np.uint8)) > 0 else 0
            if i < 4:
                recons.append((ev_imgs[i], (out * 255).astype(np.uint8)))

    # save side-by-side panels
    if recons:
        rows = [np.concatenate([o, np.full((640, 8, 3), 255, np.uint8), r], 1) for o, r in recons]
        panel = np.concatenate([np.concatenate([rows[0], rows[1]], 1)] if len(rows) >= 2 else rows, 0)
        if len(rows) >= 4:
            panel = np.concatenate([np.concatenate(rows[:2], 1), np.concatenate(rows[2:4], 1)], 0)
        outp = Path("paper/figures/fig_inversion.png")
        outp.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(outp), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
        log.log(f"saved {outp} (orig | reconstruction pairs)")

    res = {"n_train": args.n_train, "n_eval": args.n_eval, "epochs": args.epochs,
           "psnr_db_mean": round(float(np.mean(psnrs)), 2), "psnr_db_std": round(float(np.std(psnrs)), 2),
           "ssim_mean": round(float(np.mean(ssims)), 3), "ssim_std": round(float(np.std(ssims)), 3),
           "orig_imgs_with_face": of, "recon_imgs_with_face": rf, "train_s": round(time.time() - t0, 1),
           "attacker_input": "transmitted SFP (sparsity tau=0.05 + INT8) at layers 4/6/9"}
    for k, v in res.items(): log.log(f"{k}: {v}")
    log.save_json(res); log.finalize()


if __name__ == "__main__":
    main()
