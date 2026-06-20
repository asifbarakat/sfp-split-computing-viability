#!/usr/bin/env python3
"""Task-aware (detection-distilled) learned baseline: the same encoders as the MSE baseline,
trained to match the frozen neck features instead of reconstructing raw features."""

from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from output_logger import ResultLogger
from sfp_autoencoder import LAYERS, build_codecs, payload_bytes, encoder_param_bytes, SFP_INT8_PAYLOAD_KB
from train_sfp_autoencoder import (quant_dequant, qat, compute_fidelity, run_capture,
                                   inject_detect, load_img, locate_val_images, DEVICE, CONF)

RATIOS = [0.5, 0.25, 0.125]


def neck_features(model, sfp):
    """Differentiable list of the three feature maps that the Detect head consumes (the
    neck outputs), from an injected SFP dict. This is the task representation the detector
    actually uses -- a far more stable distillation target than the decoded [B,no,8400]
    output, whose L2 is dominated by large box-regression channels. Neck+head are frozen;
    gradient flows back through them into the codec."""
    B = sfp[LAYERS[0]].shape[0]
    captured = {}

    def inj(t):
        def h(m, i, o):
            return t.to(o.device).float()
        return h

    def grab(m, inp):
        captured["f"] = inp[0]          # Detect's input: list of 3 neck feature maps

    hs = [model.model.model[l].register_forward_hook(inj(sfp[l])) for l in LAYERS]
    ph = model.model.model[-1].register_forward_pre_hook(grab)
    try:
        _ = model.model(torch.zeros(B, 3, 640, 640, device=DEVICE))
    finally:
        for h in hs:
            h.remove()
        ph.remove()
    return captured["f"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-train", type=int, default=400)
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--weights", default="yolov8n.pt")
    args = ap.parse_args()
    ratios = RATIOS
    if args.smoke:
        args.n_train, args.n_eval, args.epochs, args.bs = 40, 24, 2, 8
        ratios = [0.25]

    torch.manual_seed(42); np.random.seed(42)
    from ultralytics import YOLO
    log = ResultLogger("train_taskaware_ae")
    log.log(f"device={DEVICE} n_train={args.n_train} n_eval={args.n_eval} epochs={args.epochs} "
            f"(DETECTION-DISTILLATION objective, depth=1)")
    model = YOLO(args.weights)
    model.model.to(DEVICE).eval()
    for p in model.model.parameters():
        p.requires_grad_(False)               # freeze backbone + neck + head

    paths = locate_val_images()
    if len(paths) < args.n_train + args.n_eval:
        sys.exit(f"need {args.n_train+args.n_eval} images, found {len(paths)}")
    train_paths, eval_paths = paths[:args.n_train], paths[-args.n_eval:]

    log.log("extracting training SFP features ...")
    tf = {l: [] for l in LAYERS}
    with torch.no_grad():
        for p in train_paths:
            _, _, ten = load_img(p)
            feats, _ = run_capture(model, ten)
            for l in LAYERS:
                tf[l].append(feats[l].cpu())
    train_stacks = {l: torch.cat(tf[l], 0) for l in LAYERS}
    del tf
    norm = {}
    for l in LAYERS:
        s = train_stacks[l]
        norm[l] = (s.mean(dim=(0, 2, 3), keepdim=True).to(DEVICE),
                   s.std(dim=(0, 2, 3), keepdim=True).clamp(min=1e-6).to(DEVICE))
    normf = lambda l, x: (x - norm[l][0]) / norm[l][1]
    denormf = lambda l, x: x * norm[l][1] + norm[l][0]

    log.log("extracting eval baseline + features ...")
    eval_feats, eval_base = [], []
    with torch.no_grad():
        for p in eval_paths:
            _, _, ten = load_img(p)
            feats, base = run_capture(model, ten)
            eval_feats.append({l: feats[l] for l in LAYERS})
            eval_base.append(base)

    def eval_fidelity(transform):
        fids = []
        with torch.no_grad():
            for feats, base in zip(eval_feats, eval_base):
                pipe = inject_detect(model, transform(feats))
                fids.append(compute_fidelity(base, pipe))
        return float(np.mean(fids)) * 100, float(np.std(fids)) * 100

    results = {"device": DEVICE, "n_train": args.n_train, "n_eval": args.n_eval,
               "epochs": args.epochs, "objective": "detection-distillation", "depth": 1,
               "sfp_int8_payload_kb": round(SFP_INT8_PAYLOAD_KB, 1), "taskaware": []}

    n = train_stacks[LAYERS[0]].shape[0]
    for ratio in ratios:
        codecs = build_codecs(1, ratio)
        for c in codecs.values():
            c.to(DEVICE).train()
        params = [p for c in codecs.values() for p in c.parameters()]
        opt = torch.optim.Adam(params, lr=2e-3)
        t0 = time.time()
        for ep in range(args.epochs):
            for g in opt.param_groups:
                g["lr"] = 2e-3 * 0.5 * (1 + math.cos(math.pi * ep / args.epochs))
            idx = torch.randperm(n)
            ep_loss = 0.0
            for s in range(0, n, args.bs):
                bidx = idx[s:s + args.bs]
                orig = {l: train_stacks[l][bidx].to(DEVICE) for l in LAYERS}
                with torch.no_grad():
                    teacher = [t.detach() for t in neck_features(model, orig)]
                rec = {}
                for l in LAYERS:
                    z = qat(codecs[l].encode(normf(l, orig[l])))
                    rec[l] = denormf(l, codecs[l].decode(z))
                student = neck_features(model, rec)
                # task-aware distillation: variance-normalised MSE on the neck features that
                # feed Detect, plus a light input-feature regulariser for stability.
                loss = sum(nn.functional.mse_loss(s, t) / (t.var() + 1e-6)
                           for s, t in zip(student, teacher))
                loss = loss + 0.1 * sum(nn.functional.mse_loss(rec[l], orig[l]) for l in LAYERS)
                opt.zero_grad(); loss.backward(); opt.step()
                ep_loss += loss.item()
            if ep == 0 or (ep + 1) % 10 == 0:
                log.log(f"  r{ratio} ep{ep+1}/{args.epochs} loss={ep_loss:.4f}")
        for c in codecs.values():
            c.eval()

        def ae_t(feats, codecs=codecs):
            rec = {}
            for l in LAYERS:
                z = quant_dequant(codecs[l].encode(normf(l, feats[l].float())))
                rec[l] = denormf(l, codecs[l].decode(z))
            return rec

        fmean, fstd = eval_fidelity(ae_t)
        entry = {"ratio": ratio, "payload_kb": round(payload_bytes(ratio) / 1024, 1),
                 "enc_ram_kb": round(encoder_param_bytes(1, ratio) / 1024, 1),
                 "fidelity_pct": round(fmean, 2), "fidelity_std": round(fstd, 2),
                 "train_s": round(time.time() - t0, 1)}
        results["taskaware"].append(entry)
        log.log(f"[task-aware d1 r{ratio}] payload={entry['payload_kb']}KB "
                f"RAM={entry['enc_ram_kb']}KB fidelity={entry['fidelity_pct']}%")

    for k, v in results.items():
        log.set_result(k, v)
    log.finalize()


if __name__ == "__main__":
    main()
