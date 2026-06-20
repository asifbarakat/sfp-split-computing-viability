#!/usr/bin/env python3
"""Temporal-delta SFP: on a static-camera video, transmit a full SFP keyframe every K frames and
only the thresholded inter-frame DELTA in between. Background is unchanged frame-to-frame, so the
delta is mostly suppressed by the same magnitude threshold, adding temporal redundancy on top of the
spatial sparsity. Measures payload reduction vs per-frame SFP and the behavioral fidelity of the
delta-reconstructed pipeline against the full detector. Reuses the deployed operators.

Closed-loop reconstruction (I/P-frame style) so quantization error cannot silently accumulate: each
delta is added to the previously *reconstructed* state, and a keyframe resyncs every K frames.

Usage:  python eval_temporal_delta.py                      # ultralytics sample clip
        python eval_temporal_delta.py --video clip.mp4 --frames 300 --keyint 12
Output: pi5_results/eval_temporal_delta.json
"""
from __future__ import annotations
import argparse, json, os, urllib.request
from pathlib import Path
import numpy as np
import cv2
import torch
import zstandard as zstd
from ultralytics import YOLO
from matching_robustness_experiments import extract_sfp, threshold_abs, inject_and_detect, fidelity, LAYERS, TAU
from eval_lowbit import quant_nbit

REPO = Path(__file__).resolve().parent
SAMPLE_URL = "https://github.com/ultralytics/yolov5/releases/download/v1.0/video.mp4"


def _codes_kb(blobs):
    return len(zstd.ZstdCompressor(level=3).compress(b"".join(blobs))) / 1024


def keyframe(raw, bits):
    """Full SFP payload + reconstructed state (threshold -> 6-bit per-channel -> zstd)."""
    recon, blobs = {}, []
    for l in LAYERS:
        deq, codes = quant_nbit(threshold_abs(raw[l], TAU), bits, True)
        recon[l] = deq
        blobs.append(codes.cpu().numpy().tobytes())
    return recon, _codes_kb(blobs)


def deltaframe(raw, prev_recon, bits, tau_d):
    """Thresholded inter-frame delta payload + new reconstructed state."""
    recon, blobs = {}, []
    for l in LAYERS:
        d = threshold_abs(raw[l] - prev_recon[l], tau_d)   # suppress unchanged background
        deq, codes = quant_nbit(d, bits, True)
        recon[l] = prev_recon[l] + deq
        blobs.append(codes.cpu().numpy().tobytes())
    return recon, _codes_kb(blobs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="")
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--keyint", type=int, default=12, help="keyframe every K frames")
    ap.add_argument("--bits", type=int, default=6)
    ap.add_argument("--tau-delta", type=float, default=TAU)
    args = ap.parse_args()

    vid = args.video
    if not vid:
        vid = "test_traffic.mp4"
        if not os.path.exists(vid):
            print("[downloading sample static-camera clip]")
            urllib.request.urlretrieve(SAMPLE_URL, vid)
    model = YOLO("yolov8n.pt")
    cap = cv2.VideoCapture(vid)

    per_frame_kb, delta_kb, fids = [], [], []
    prev_recon, i = None, 0
    while i < args.frames:
        ok, frame = cap.read()
        if not ok:
            break
        f = cv2.resize(frame, (640, 640))
        raw, base = extract_sfp(model, f)                  # base = full-detector detections
        # (1) per-frame SFP cost (the paper's current approach: full SFP every frame)
        _, full_kb = keyframe(raw, args.bits)
        per_frame_kb.append(full_kb)
        # (2) temporal: keyframe every K, else delta -- closed loop
        if prev_recon is None or i % args.keyint == 0:
            recon, kb = keyframe(raw, args.bits)
        else:
            recon, kb = deltaframe(raw, prev_recon, args.bits, args.tau_delta)
        delta_kb.append(kb)
        prev_recon = recon
        pipe = inject_and_detect(model, recon, f)
        fids.append(fidelity(base, pipe, "greedy"))
        i += 1
        if i % 50 == 0:
            print(f"  {i} frames | per-frame {np.mean(per_frame_kb):.1f} KB | temporal {np.mean(delta_kb):.1f} KB")
    cap.release()

    pf, dt = float(np.mean(per_frame_kb)), float(np.mean(delta_kb))
    res = {
        "video": os.path.basename(vid), "frames": len(per_frame_kb), "keyint": args.keyint,
        "bits": args.bits, "tau_delta": args.tau_delta,
        "per_frame_sfp_kb": round(pf, 1),
        "temporal_delta_kb": round(dt, 1),
        "payload_reduction_pct": round(100 * (1 - dt / pf), 1) if pf else 0.0,
        "mean_fidelity_pct": round(float(np.mean(fids)) * 100, 2),
        "fidelity_std": round(float(np.std(fids)) * 100, 2),
        "delta_frame_mean_kb": round(float(np.mean([k for j, k in enumerate(delta_kb) if j % args.keyint != 0])), 1)
        if len(delta_kb) > args.keyint else None,
    }
    (REPO / "pi5_results").mkdir(exist_ok=True)
    out = REPO / "pi5_results" / f"eval_temporal_delta_{Path(vid).stem}.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
