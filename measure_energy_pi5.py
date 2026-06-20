#!/usr/bin/env python3
"""
measure_energy_pi5.py -- Energy per frame on a Raspberry Pi 5 using ONLY the Pi.

The Pi 5 PMIC exposes per-rail voltage and current through `vcgencmd pmic_read_adc`.
Summing V*I over all rails gives on-board power (W). We sample that while running each
processing path, integrate over the active window, subtract the idle baseline, and divide
by the number of frames to get Joules/frame.

Measured paths (all CPU-only):
  * full              -- full YOLOv8n inference (backbone + neck + head)            [server-style]
  * sfp_edge          -- YOLOv8n backbone (Layers 0-9) + sparsity(tau) + INT8       [INT8 reference]
  * sfp_edge_deployed -- backbone (0-9) + sparsity + 6-bit PER-CHANNEL + zstd        [RECOMMENDED config]
  * jpeg              -- cv2 JPEG encode of the frame                               [pixel-space baseline]

The sfp_edge_deployed path is the recommended 270 KB operating point; comparing it to sfp_edge
(the INT8 700 KB reference) gives the real on-device latency/energy cost of per-channel
quantization + zstd entropy coding, rather than asserting the deployed config as a lower bound.
Requires `pip install zstandard`.

Run on the Pi (it must be the physical Pi 5; vcgencmd pmic_read_adc returns nothing else):
    # stock profile (4 cores @ 2.4 GHz) -- nothing to set
    python measure_energy_pi5.py --frames 100 --repeats 3 --tag stock

    # throttled IoT-gateway profile (set BEFORE running):
    #   echo 2 | sudo tee /sys/devices/system/cpu/cpu{2,3}/online   # disable 2 cores
    #   sudo cpufreq-set -g userspace; sudo cpufreq-set -f 1.5GHz     # cap clock
    python measure_energy_pi5.py --frames 100 --repeats 3 --tag throttled

Caveats:
  * pmic_read_adc measures on-board rails, NOT wall-plug power; it excludes PSU conversion
    loss and some peripheral draw. It is the standard no-extra-hardware method and is valid
    for the RELATIVE comparison between paths, which is the point.
  * ADC accuracy is ~few %; sampling is ~20-50 Hz. We therefore use N>=100 frames and
    integrate over the whole window (not per-frame instantaneous readings).
  * Log temperature; thermal throttling changes power. Keep the room/cooling constant.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

LAYERS = [4, 6, 9]
TAU = 0.05
# vcgencmd pmic_read_adc lines look like (note: some kernels append _A/_V to the rail):
#   "3V3_SYS_A current(1)=0.0297A"   /   "3V3_SYS_V volt(17)=3.2937V"
# i.e. <RAIL[_A|_V]> <current|volt>(<idx>)=<value><A|V>. read_power_w() strips the
# trailing _A/_V so a rail's current and voltage pair under one key.
_RAIL = re.compile(r"(\S+)\s+(current|volt)\(\d+\)=([0-9.]+)([AV])")


# --------------------------------------------------------------------------- #
# PMIC power sampling
# --------------------------------------------------------------------------- #
def read_power_w() -> float:
    """Return instantaneous board power (W) = sum of V*I over all PMIC rails."""
    out = subprocess.run(["vcgencmd", "pmic_read_adc"], capture_output=True, text=True).stdout
    volts, amps = {}, {}
    for name, kind, val, unit in _RAIL.findall(out):
        # Some Pi kernels append the type to the rail name (e.g. "3V7_WL_SW_A" /
        # "3V7_WL_SW_V"); strip it so the current and voltage of a rail share one key.
        base = name.removesuffix("_A").removesuffix("_V")
        (amps if unit == "A" else volts)[base] = float(val)
    return sum(amps[n] * volts[n] for n in amps if n in volts)


def read_temp_c() -> float:
    out = subprocess.run(["vcgencmd", "measure_temp"], capture_output=True, text=True).stdout
    m = re.search(r"([\d.]+)", out)
    return float(m.group(1)) if m else float("nan")


class PowerSampler(threading.Thread):
    """Polls board power as fast as the PMIC allows; stores (t, watts) samples."""

    def __init__(self):
        super().__init__(daemon=True)
        self._stop_event = threading.Event()
        self.samples: list[tuple[float, float]] = []

    def run(self):
        while not self._stop_event.is_set():
            self.samples.append((time.perf_counter(), read_power_w()))

    def stop(self):
        self._stop_event.set()
        self.join()


def integrate(samples: list[tuple[float, float]]) -> tuple[float, float, float]:
    """Trapezoidal integral -> (joules, duration_s, mean_watts)."""
    if len(samples) < 2:
        return 0.0, 0.0, 0.0
    t = [s[0] for s in samples]
    p = [s[1] for s in samples]
    joules = sum((p[i] + p[i + 1]) / 2 * (t[i + 1] - t[i]) for i in range(len(t) - 1))
    dur = t[-1] - t[0]
    return joules, dur, joules / dur if dur else 0.0


# --------------------------------------------------------------------------- #
# Work paths
# --------------------------------------------------------------------------- #
def quantize_int8(tensor):
    mn, mx = float(tensor.min()), float(tensor.max())
    scale = (mx - mn) / 255.0
    if scale == 0:
        return tensor.to(torch.uint8), 1.0, mn
    q = torch.round((tensor - mn) / scale).clamp(0, 255).to(torch.uint8)
    return q, scale, mn


class _StopForward(Exception):
    pass


def make_full(model, img):
    def work():
        model(img, verbose=False)
    return work


def make_sfp_edge(model, img):
    """Backbone (0-9) + sparsity + INT8 only. A hook on layer 9 aborts the forward
    right after the backbone so neck/head compute is not included."""
    feats: dict[int, torch.Tensor] = {}

    def hook(layer, raise_after):
        def _h(m, i, o):
            feats[layer] = o.detach()
            if raise_after:
                raise _StopForward()
        return _h

    def work():
        feats.clear()
        handles = [model.model.model[4].register_forward_hook(hook(4, False)),
                   model.model.model[6].register_forward_hook(hook(6, False)),
                   model.model.model[9].register_forward_hook(hook(9, True))]
        try:
            model(img, verbose=False)
        except _StopForward:
            pass
        finally:
            for h in handles:
                h.remove()
        for l in LAYERS:                       # zero-param compression
            t = feats[l].float()
            t = torch.where(t.abs() < TAU, torch.zeros_like(t), t)
            quantize_int8(t)
    return work


def quant_per_channel(t, bits=6):
    """Per-channel min-max n-bit quantization (the deployed config); returns uint8 codes."""
    levels = (1 << bits) - 1
    mn = t.amin(dim=(0, 2, 3), keepdim=True)
    mx = t.amax(dim=(0, 2, 3), keepdim=True)
    scale = torch.clamp((mx - mn) / levels, min=1e-8)
    return torch.round((t - mn) / scale).clamp(0, levels).to(torch.uint8)


def make_sfp_edge_deployed(model, img, bits=6, zlevel=3):
    """Deployed edge config: backbone (0-9) + sparsity + 6-bit PER-CHANNEL quant + zstd entropy
    coding (the recommended 270 KB operating point). Same layer-9 early-abort as make_sfp_edge."""
    import zstandard as zstd
    cctx = zstd.ZstdCompressor(level=zlevel)   # level 3 = the deployable fast setting
    feats: dict[int, torch.Tensor] = {}

    def hook(layer, raise_after):
        def _h(m, i, o):
            feats[layer] = o.detach()
            if raise_after:
                raise _StopForward()
        return _h

    def work():
        feats.clear()
        handles = [model.model.model[4].register_forward_hook(hook(4, False)),
                   model.model.model[6].register_forward_hook(hook(6, False)),
                   model.model.model[9].register_forward_hook(hook(9, True))]
        try:
            model(img, verbose=False)
        except _StopForward:
            pass
        finally:
            for h in handles:
                h.remove()
        blobs = []
        for l in LAYERS:                       # zero-param compression (deployed)
            t = feats[l].float()
            t = torch.where(t.abs() < TAU, torch.zeros_like(t), t)
            blobs.append(quant_per_channel(t, bits).cpu().numpy().tobytes())
        cctx.compress(b"".join(blobs))         # entropy-coded payload (timed, result discarded)
    return work


def make_jpeg(img_bgr, quality=75):
    def work():
        cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return work


# --------------------------------------------------------------------------- #
# Measurement driver
# --------------------------------------------------------------------------- #
def measure(label: str, work, n_frames: int, idle_w: float) -> dict:
    for _ in range(5):           # warm-up (lazy init, caches, clocks)
        work()
    sampler = PowerSampler()
    sampler.start()
    t0 = time.perf_counter()
    for _ in range(n_frames):
        work()
    wall = time.perf_counter() - t0
    sampler.stop()

    joules, dur, mean_w = integrate(sampler.samples)
    dyn_joules = joules - idle_w * dur                      # idle-subtracted
    return {
        "label": label,
        "frames": n_frames,
        "wall_s": round(wall, 3),
        "samples": len(sampler.samples),
        "mean_power_w": round(mean_w, 3),
        "dynamic_power_w": round(mean_w - idle_w, 3),
        "latency_ms_per_frame": round(wall / n_frames * 1000, 2),
        "energy_j_per_frame_total": round(joules / n_frames, 4),
        "energy_j_per_frame_dynamic": round(dyn_joules / n_frames, 4),
    }


def measure_idle(seconds: float) -> float:
    s = PowerSampler()
    s.start()
    time.sleep(seconds)
    s.stop()
    _, _, mean_w = integrate(s.samples)
    return mean_w


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--idle-seconds", type=float, default=8.0)
    ap.add_argument("--image", default="test_image.jpg")
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--tag", default="stock", help="profile label, e.g. stock or throttled")
    args = ap.parse_args()

    # sanity: are we actually on a Pi 5 with PMIC ADC?
    if read_power_w() <= 0:
        raise SystemExit("vcgencmd pmic_read_adc returned no power -- run this on the Pi 5.")

    torch.manual_seed(42)
    model = YOLO(args.weights)
    img_bgr = cv2.imread(args.image)
    if img_bgr is None:
        raise SystemExit(f"could not read {args.image}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (640, 640))

    paths = {
        "full": make_full(model, img_resized),
        "sfp_edge": make_sfp_edge(model, img_resized),
        "sfp_edge_deployed": make_sfp_edge_deployed(model, img_resized),
        "jpeg": make_jpeg(img_bgr, quality=75),
    }

    print(f"[idle] sampling {args.idle_seconds}s ...")
    idle_w = measure_idle(args.idle_seconds)
    print(f"[idle] baseline = {idle_w:.3f} W   temp = {read_temp_c():.1f} C")

    runs: dict[str, list[dict]] = {k: [] for k in paths}
    for r in range(args.repeats):
        for name, work in paths.items():
            res = measure(name, work, args.frames, idle_w)
            runs[name].append(res)
            print(f"[{args.tag}] rep {r+1} {name:9s} "
                  f"{res['latency_ms_per_frame']:7.1f} ms/frame  "
                  f"{res['mean_power_w']:.2f} W  "
                  f"{res['energy_j_per_frame_dynamic']:.3f} J/frame (dyn)")

    # aggregate mean +/- std across repeats
    summary = {}
    for name, lst in runs.items():
        def ms(key):
            v = np.array([d[key] for d in lst])
            return {"mean": round(float(v.mean()), 4), "std": round(float(v.std(ddof=1) if len(v) > 1 else 0.0), 4)}
        summary[name] = {k: ms(k) for k in
                         ["latency_ms_per_frame", "mean_power_w", "dynamic_power_w",
                          "energy_j_per_frame_total", "energy_j_per_frame_dynamic"]}

    out = {
        "script": "measure_energy_pi5",
        "tag": args.tag,
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "idle_power_w": round(idle_w, 3),
        "temp_start_c": read_temp_c(),
        "config": {"frames": args.frames, "repeats": args.repeats, "tau": TAU},
        "runs": runs,
        "summary": summary,
    }
    fn = Path(f"pi5_results/measure_energy_pi5_{args.tag}_{out['timestamp']}.json")
    fn.parent.mkdir(exist_ok=True)
    fn.write_text(json.dumps(out, indent=2))
    print(f"\n[saved] {fn}")
    print("\n=== SUMMARY (J/frame, idle-subtracted) ===")
    for name, s in summary.items():
        e = s["energy_j_per_frame_dynamic"]
        print(f"  {name:9s} {e['mean']:.3f} +/- {e['std']:.3f} J/frame")


if __name__ == "__main__":
    main()
