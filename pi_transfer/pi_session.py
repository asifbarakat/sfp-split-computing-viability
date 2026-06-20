#!/usr/bin/env python3
"""
pi_session.py -- ONE batched on-device measurement session for the Raspberry Pi 5.

Run this ON THE PI (it needs the PMIC + ARM CPU). It bundles every on-device measurement
the paper needs so the Pi only has to be booted once per power profile:

  1. Energy per frame (PMIC vcgencmd, idle-subtracted) for: full YOLOv8n, SFP edge pipeline,
     JPEG encode.                                                          -> energy table
  2. Learned-encoder compute tax: latency (1000 iters) + persistent RAM for the 1/2/3-layer
     conv encoders (sfp_autoencoder.py) and the zero-parameter SFP compressor. -> Table 14
  3. T_Edge: backbone(0-9) + sparsity + INT8, 1000 iters.                  -> latency model

Usage (one SSH session, no reboot between profiles -- see runbook in REPRODUCE.md):
    python pi_session.py --profile stock
    # ... set throttle (disable cores + cap clock) ...
    python pi_session.py --profile throttled

Output: pi5_results_from_pi/pi_session_<profile>_<timestamp>.json
"""

from __future__ import annotations

import argparse
import time
import numpy as np
import torch

from output_logger import ResultLogger
from sfp_autoencoder import LAYERS, SFP_SHAPES, DEPTHS, RATIOS, build_encoder, encoder_param_bytes
# reuse the validated PMIC + work-path helpers (import is side-effect free)
from measure_energy_pi5 import (read_power_w, read_temp_c, PowerSampler, integrate,
                                make_full, make_sfp_edge, make_jpeg, measure, measure_idle)

import cv2
from ultralytics import YOLO

TAU = 0.05


class _Stop(Exception):
    pass


def time_calls(work, iters):
    """Return (mean, std, p95, p99) latency in ms over `iters` calls (after warm-up)."""
    for _ in range(10):
        work()
    lat = []
    for _ in range(iters):
        t = time.perf_counter()
        work()
        lat.append((time.perf_counter() - t) * 1000)
    a = np.array(lat)
    return {"mean_ms": round(float(a.mean()), 3), "std_ms": round(float(a.std(ddof=1)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3),
            "p99_ms": round(float(np.percentile(a, 99)), 3)}


def capture_sfp(model, img):
    feats = {}

    def mk(l, last):
        def h(m, i, o):
            feats[l] = o.detach()
            if last:
                raise _Stop()
        return h

    hs = [model.model.model[4].register_forward_hook(mk(4, False)),
          model.model.model[6].register_forward_hook(mk(6, False)),
          model.model.model[9].register_forward_hook(mk(9, True))]
    try:
        model(img, verbose=False)
    except _Stop:
        pass
    for h in hs:
        h.remove()
    return feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True, choices=["stock", "throttled"])
    ap.add_argument("--frames", type=int, default=100)     # energy frames
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--enc-iters", type=int, default=1000)  # compute-tax iters
    ap.add_argument("--idle-seconds", type=float, default=8.0)
    ap.add_argument("--image", default="test_image.jpg")
    ap.add_argument("--weights", default="yolov8n.pt")
    args = ap.parse_args()

    if read_power_w() <= 0:
        raise SystemExit("PMIC returned no power -- run this on the physical Pi 5.")

    torch.manual_seed(42)
    logger = ResultLogger(f"pi_session_{args.profile}",
                          results_dir="pi5_results_from_pi")
    logger.log(f"profile={args.profile}  temp={read_temp_c():.1f}C")

    model = YOLO(args.weights)
    img_bgr = cv2.imread(args.image)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (640, 640))

    # ---- 1. ENERGY ------------------------------------------------------- #
    logger.log_section("ENERGY (PMIC, idle-subtracted)")
    idle_w = measure_idle(args.idle_seconds)
    logger.log(f"idle baseline = {idle_w:.3f} W")
    energy = {}
    paths = {"full": make_full(model, img_resized),
             "sfp_edge": make_sfp_edge(model, img_resized),
             "jpeg": make_jpeg(img_bgr, 75)}
    for name, work in paths.items():
        reps = [measure(name, work, args.frames, idle_w) for _ in range(args.repeats)]
        energy[name] = reps
        ej = np.mean([r["energy_j_per_frame_dynamic"] for r in reps])
        logger.log(f"  {name:9s} {ej:.3f} J/frame (dyn)")

    # ---- 2. COMPUTE TAX: encoders vs SFP --------------------------------- #
    logger.log_section("COMPUTE TAX: learned encoders vs zero-parameter SFP")
    feats = capture_sfp(model, img_resized)

    def sfp_compress():
        for l in LAYERS:
            t = feats[l].float()
            s = torch.where(t.abs() < TAU, torch.zeros_like(t), t)
            mn, mx = s.min(), s.max()
            scale = torch.clamp((mx - mn) / 255.0, min=1e-8)
            torch.round((s - mn) / scale).clamp(0, 255).to(torch.uint8)

    compute_tax = {"sfp": {**time_calls(sfp_compress, args.enc_iters), "ram_kb": 0.0}}
    logger.log(f"  SFP (zero-param)  {compute_tax['sfp']['mean_ms']} ms  0.0 KB")

    # build encoders once per (depth, ratio); ratio=0.5 rows are the Table 14 1/2/3-layer set
    encoders = {}
    for depth in DEPTHS:
        for ratio in RATIOS:
            encs = {l: build_encoder(SFP_SHAPES[l][0], depth, ratio).eval() for l in LAYERS}
            encoders[(depth, ratio)] = encs

    enc_results = []
    with torch.no_grad():
        for (depth, ratio), encs in encoders.items():
            def enc_work(encs=encs):
                for l in LAYERS:
                    encs[l](feats[l].float())
            stats = time_calls(enc_work, args.enc_iters)
            stats.update({"depth": depth, "ratio": ratio,
                          "ram_kb": round(encoder_param_bytes(depth, ratio) / 1024, 1)})
            enc_results.append(stats)
            logger.log(f"  enc d{depth} r{ratio}  {stats['mean_ms']} ms  {stats['ram_kb']} KB")
    compute_tax["encoders"] = enc_results

    # ---- 3. T_EDGE ------------------------------------------------------- #
    logger.log_section("T_EDGE: backbone(0-9) + sparsity + INT8")
    def t_edge():
        capture_sfp(model, img_resized)
        sfp_compress()
    tedge = time_calls(t_edge, args.enc_iters)
    logger.log(f"  T_Edge = {tedge['mean_ms']} ms")

    logger.set_result("profile", args.profile)
    logger.set_result("idle_power_w", round(idle_w, 3))
    logger.set_result("temp_c", read_temp_c())
    logger.set_result("energy", energy)
    logger.set_result("compute_tax", compute_tax)
    logger.set_result("t_edge", tedge)
    logger.finalize()


if __name__ == "__main__":
    main()
