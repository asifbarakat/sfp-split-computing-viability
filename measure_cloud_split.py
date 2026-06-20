#!/usr/bin/env python3
"""
measure_cloud_split.py -- Cloud-side cost decomposition for the compute-placement break-even.

The SFP server runs only the neck+head (layers 10-22) on injected features; a pixel-codec
server (JPEG/H.264/H.265) must decode each frame and run the FULL detector (backbone + neck +
head). This script measures, on the cloud surrogate (this desktop CPU, matching the paper's
T_Cloud model), the full-network and backbone-only forward times, derives the neck+head time,
and reports two design quantities:

  * server fan-out  = T_full / T_neckhead   (how many more streams one SFP server sustains)
  * bandwidth crossover B* for single-stream latency vs a codec of payload P_codec:
        SFP wins when  B > 8*(P_SFP - P_codec) / T_backbone

All times are CPU forward passes (torch, no_grad), mean over many iterations after warm-up.
"""

from __future__ import annotations
import platform
import time
import numpy as np
import torch
from ultralytics import YOLO
from output_logger import ResultLogger

ITERS, WARMUP = 200, 20
# SFP payloads: dense INT8 (conservatively-measured HIL anchor) and the recommended
# 6-bit per-channel + entropy-coded operating point (mAP-lossless on COCO and VisDrone).
P_SFP_VARIANTS = {"dense INT8 (700 KB)": 700.0, "6b/per-channel+entropy (270 KB)": 270.0}
CODECS = {"JPEG full-quality (163KB)": 163.0, "JPEG ~500KB (97.6%)": 309.0,
          "JPEG ~200KB (97.1%)": 187.0, "H.265 CRF18 (92.7%)": 124.0, "H.264 CRF18 (94.8%)": 119.0}


class _Stop(Exception):
    pass


def time_forward(net, x, abort_layer=None):
    if abort_layer is not None:
        def hook(m, i, o):
            raise _Stop()
        h = net.model[abort_layer].register_forward_hook(hook)
    try:
        for _ in range(WARMUP):
            try:
                with torch.no_grad():
                    net(x)
            except _Stop:
                pass
        lat = []
        for _ in range(ITERS):
            t = time.perf_counter()
            try:
                with torch.no_grad():
                    net(x)
            except _Stop:
                pass
            lat.append((time.perf_counter() - t) * 1000)
    finally:
        if abort_layer is not None:
            h.remove()
    return float(np.mean(lat)), float(np.std(lat))


def main():
    log = ResultLogger("measure_cloud_split")
    log.log(f"CPU: {platform.processor()}")
    torch.set_grad_enabled(False)
    model = YOLO("yolov8n.pt")
    net = model.model.to("cpu").eval()
    x = torch.rand(1, 3, 640, 640)

    t_full, s_full = time_forward(net, x)
    t_bb, s_bb = time_forward(net, x, abort_layer=9)   # backbone = layers 0-9
    t_nh = max(t_full - t_bb, 1e-6)                     # neck+head = layers 10-22

    fanout = t_full / t_nh
    log.log_section("CLOUD-SIDE COST DECOMPOSITION (desktop CPU, layers of YOLOv8n)")
    log.log(f"  T_full (0-22)      = {t_full:.2f} ms  (+/- {s_full:.2f})")
    log.log(f"  T_backbone (0-9)   = {t_bb:.2f} ms  (+/- {s_bb:.2f})")
    log.log(f"  T_neckhead (10-22) = {t_nh:.2f} ms   <- SFP server runs only this")
    log.log(f"  Server fan-out (T_full / T_neckhead) = {fanout:.2f}x")

    log.log_section("SINGLE-STREAM BANDWIDTH CROSSOVER  B* = 8*(P_SFP - P_codec) / T_backbone")
    crossover = {}
    for sfp_name, p_sfp in P_SFP_VARIANTS.items():
        crossover[sfp_name] = {}
        log.log(f"  P_SFP = {sfp_name}:")
        for name, p_codec in CODECS.items():
            delta_kb = p_sfp - p_codec
            b_star_mbps = (8 * delta_kb * 1024) / (t_bb / 1000) / 1e6   # negative => SFP already smaller
            crossover[sfp_name][name] = round(b_star_mbps, 1)
            tag = "(SFP already smaller)" if delta_kb < 0 else ""
            log.log(f"    vs {name:<26}: dPayload={delta_kb:7.0f} KB -> B* = {b_star_mbps:7.1f} Mbps {tag}")
    log.log("  (above B*: SFP wins single-stream latency; below: the codec wins)")

    log.set_result("cpu", platform.processor())
    log.set_result("t_full_ms", round(t_full, 2))
    log.set_result("t_backbone_ms", round(t_bb, 2))
    log.set_result("t_neckhead_ms", round(t_nh, 2))
    log.set_result("server_fanout", round(fanout, 2))
    log.set_result("bandwidth_crossover_mbps", crossover)
    log.finalize()


if __name__ == "__main__":
    main()
