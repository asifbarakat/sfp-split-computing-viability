#!/usr/bin/env python3
"""
b5_server_ubuntu_suite.py — Locked Option B Clean Ubuntu Server Benchmark Suite (B4 & B5)
==========================================================================================
Obeys AGENTS.md Rules 1, 2, 3, 4, and 7 (ZERO Windows/Linux OS mixing!):
  Run ALL server latency, energy, concurrency, and Pi-5 HIL endpoints together on a single
  clean Ubuntu Live USB (/sys/class/powercap/intel-rapl + os.sched_setaffinity).

Subcommands:
  1. --mode gate
       Verifies Linux RAPL monotonicity, 60 s idle stability (SD < 5%), and 3-trial
       YOLOv8n steady-state repeatability (<= +/-3%) after mandatory 35 s PL1 pre-soak.
  2. --mode single
       Single-Stream Low-Latency Mode (W=1, multi-thread intra-op PyTorch) across
       Full Detector (+ imdecode + NMS) vs SFP-Dense-INT8 vs SFP-6bPC-zstd (+ zstd-dec +
       dequant + isolated neck+head + NMS) vs Task-Aware AE (+ AE-decode + neck+head + NMS)
       on YOLOv8n, YOLOv5nu, YOLO11n, EfficientDet-D0, Faster R-CNN-MobileNetV3-FPN:
       measures latency (mean/SD/p95/p99), peak RSS RAM, AND idle-subtracted CPU Package
       Energy (J/frame, 3 x 30 s steady-state trials after mandatory 35 s PL1 pre-soak).
  3. --mode multicam
       Multi-Camera Concurrent Scalability (R4.10): real async TCP ingestion + multi-process
       worker pool (OMP_NUM_THREADS=1, torch.set_num_threads(1) per worker), programmatically
       pinned via eval_core.discover_cpu_topology() to BOTH:
         - W = 4 P-core-pinned (Golden Cove physical P-cores, HT idle -> clean unimodal tail)
         - W = 8 Full-chip (4P + 4E physical cores -> peak throughput + hybrid tail skew)
       sweeping K in {1, 2, 4, 8, 12, 16, 24, 32, 48, 64} concurrent camera streams at 1 FPS
       (and saturation rate), measuring strictly empirical throughput (FPS), queueing delay
       (mean/p95/p99), stage-wise latency (TCP I/O, decode/dequant, DNN+NMS), CPU %, RSS RAM,
       SLA drop rate (>500 ms), and measured K_max ratio (ZERO baked-in projections!).
  4. --mode hil-server --port 65432 [--tls]
       Live TCP / TLS 1.3 AEAD server endpoint for Pi 5 -> Ubuntu tc/netem sweeps
       (1-500 Mbps crossover, 2-5 s blackout LIFO vs bufferbloat, TLS 1.3 overhead).

Outputs: pi5_results/b5_ubuntu_<mode>.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import queue
import socket
import ssl
import statistics
import struct
import threading
import time
from typing import Any

import cv2
import numpy as np
import psutil
import torch
from ultralytics import YOLO

import eval_core as ec

REPO = Path(__file__).resolve().parent
OUT_DIR = REPO / "pi5_results"

# --------------------------------------------------------------------------- #
# Linux sysfs Intel RAPL (Two-Point Cumulative Reads, Zero Polling — Rule 1)
# --------------------------------------------------------------------------- #
class LinuxRapl:
    """Wraparound-safe two-point reader for /sys/class/powercap/intel-rapl:0."""

    def __init__(self) -> None:
        base = Path("/sys/class/powercap/intel-rapl:0")
        if not (base / "energy_uj").exists():
            raise RuntimeError(f"Linux RAPL sysfs not found at {base}. Run with sudo or readable powercap.")
        self.pkg_energy = base / "energy_uj"
        self.pkg_max = int((base / "max_energy_range_uj").read_text().strip())
        # Optional PP0 (cores) subdomain cross-check
        self.pp0_energy = None
        self.pp0_max = 0
        for sub in sorted(base.glob("intel-rapl:0:*")):
            nm = (sub / "name").read_text().strip().lower()
            if "core" in nm:
                self.pp0_energy = sub / "energy_uj"
                self.pp0_max = int((sub / "max_energy_range_uj").read_text().strip())
                break

    def read_point(self) -> tuple[int, int, float]:
        t = time.perf_counter()
        pkg = int(self.pkg_energy.read_text().strip())
        pp0 = int(self.pp0_energy.read_text().strip()) if self.pp0_energy else 0
        return pkg, pp0, t

    def delta_joules(self, p0: tuple[int, int, float], p1: tuple[int, int, float]) -> dict[str, float]:
        dp = p1[0] - p0[0]
        if dp < 0:
            dp += self.pkg_max
        dc = p1[1] - p0[1]
        if dc < 0 and self.pp0_max > 0:
            dc += self.pp0_max
        dt = max(1e-9, p1[2] - p0[2])
        ej_pkg = dp * 1e-6
        ej_pp0 = dc * 1e-6
        return {
            "duration_s": dt,
            "pkg_joules": ej_pkg,
            "pp0_joules": ej_pp0,
            "pkg_watts": ej_pkg / dt,
            "pp0_watts": ej_pp0 / dt,
        }


def measure_idle_power(rapl: LinuxRapl, settle_s: float = 10.0, n_windows: int = 12, win_s: float = 5.0) -> dict[str, Any]:
    print(f"  [Idle] Settling {settle_s:.0f} s, then measuring {n_windows*win_s:.0f} s idle PKG power ({n_windows}x{win_s:.0f} s)...")
    time.sleep(settle_s)
    ws = []
    p_first = rapl.read_point()
    prev = p_first
    for i in range(n_windows):
        time.sleep(win_s)
        cur = rapl.read_point()
        d = rapl.delta_joules(prev, cur)
        ws.append(d["pkg_watts"])
        print(f"    window {i+1:2d}/{n_windows}: PKG={d['pkg_watts']:6.3f} W | PP0={d['pp0_watts']:6.3f} W")
        prev = cur
    tot = rapl.delta_joules(p_first, prev)
    mean_w = float(statistics.mean(ws))
    sd_w = float(statistics.stdev(ws)) if len(ws) > 1 else 0.0
    cv_pct = (sd_w / mean_w * 100.0) if mean_w > 0 else 999.0
    return {
        "total_mean_pkg_w": round(tot["pkg_watts"], 4),
        "win_mean_pkg_w": round(mean_w, 4),
        "win_sd_pkg_w": round(sd_w, 4),
        "win_cv_pct": round(cv_pct, 2),
        "pass_lt_5pct": bool(cv_pct < 5.0),
        "windows_w": [round(x, 4) for x in ws],
    }


def pl1_presoak(fn, rapl: LinuxRapl | None = None, soak_s: float = 35.0) -> dict[str, float]:
    """Mandatory 35 s continuous inference pre-soak (Rule 1 — decays Alder Lake 28 s PL2 turbo into PL1)."""
    fn()  # untimed init
    p0 = rapl.read_point() if rapl else None
    t0 = time.perf_counter()
    n = 0
    while (time.perf_counter() - t0) < soak_s:
        fn()
        n += 1
    dt = time.perf_counter() - t0
    w = rapl.delta_joules(p0, rapl.read_point())["pkg_watts"] if (rapl and p0) else 0.0
    print(f"    [PL1 {soak_s}s pre-soak] {n} frames in {dt:.2f} s | mean PKG={w:.2f} W")
    return {"soak_frames": n, "soak_s": round(dt, 2), "soak_pkg_w": round(w, 2)}


def measure_steady_energy_and_latency(
    fn,
    rapl: LinuxRapl,
    idle_w: float,
    trials: int = 3,
    trial_s: float = 30.0,
    do_presoak: bool = True,
    presoak_s: float = 35.0,
    retry_on_fail: bool = True,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Two-point RAPL energy + latency measurement across 3 steady-state trials after PL1 pre-soak."""
    def _run_once(soak_dur: float, run_soak: bool) -> dict[str, Any]:
        soak_info = pl1_presoak(fn, rapl, soak_s=soak_dur) if run_soak else {}
        trial_rows = []
        all_lats = []

        for tr in range(trials):
            lats = []
            p0 = rapl.read_point()
            t_start = time.perf_counter()
            while (time.perf_counter() - t_start) < trial_s:
                ts = time.perf_counter()
                fn()
                lats.append((time.perf_counter() - ts) * 1000.0)
            p1 = rapl.read_point()
            d = rapl.delta_joules(p0, p1)
            n = len(lats)
            dyn_j = max(0.0, d["pkg_joules"] - idle_w * d["duration_s"]) / max(1, n)
            tot_j = d["pkg_joules"] / max(1, n)
            all_lats.extend(lats)
            row = {
                "trial": tr + 1,
                "frames": n,
                "duration_s": round(d["duration_s"], 3),
                "mean_lat_ms": round(float(np.mean(lats)), 2),
                "p95_lat_ms": round(float(np.percentile(lats, 95)), 2),
                "p99_lat_ms": round(float(np.percentile(lats, 99)), 2),
                "pkg_watts": round(d["pkg_watts"], 3),
                "pp0_watts": round(d["pp0_watts"], 3),
                "total_j_per_frame": round(tot_j, 5),
                "dyn_j_per_frame": round(dyn_j, 5),
            }
            trial_rows.append(row)
            print(
                f"      Trial {tr+1}/{trials}: n={n:4d} | lat={row['mean_lat_ms']:6.2f} ms (p95={row['p95_lat_ms']:6.2f}) | "
                f"PKG={row['pkg_watts']:5.2f} W | dyn={row['dyn_j_per_frame']:.4f} J/f"
            )

        dyns = [r["dyn_j_per_frame"] for r in trial_rows]
        mean_dyn = float(statistics.mean(dyns))
        sd_dyn = float(statistics.stdev(dyns)) if len(dyns) > 1 else 0.0
        max_dev_pct = max(abs(x - mean_dyn) / max(1e-9, mean_dyn) * 100.0 for x in dyns)
        res_once = {
            "presoak": soak_info,
            "trials": trial_rows,
            "mean_lat_ms": round(float(np.mean(all_lats)), 2),
            "sd_lat_ms": round(float(np.std(all_lats, ddof=1)), 2),
            "p95_lat_ms": round(float(np.percentile(all_lats, 95)), 2),
            "p99_lat_ms": round(float(np.percentile(all_lats, 99)), 2),
            "mean_dyn_j_per_frame": round(mean_dyn, 5),
            "sd_dyn_j_per_frame": round(sd_dyn, 5),
            "max_trial_dev_pct": round(max_dev_pct, 2),
            "pass_3pct_gate": bool(max_dev_pct <= 3.0),
            "rss_mb": round(psutil.Process().memory_info().rss / (1024 * 1024), 1),
        }
        if extra_meta:
            res_once.update(extra_meta)
        return res_once

    res = _run_once(presoak_s, do_presoak)
    if retry_on_fail and not res["pass_3pct_gate"]:
        print(f"      [retry] max_dev={res['max_trial_dev_pct']:.2f}% > 3.0%; running one 35 s re-soak + 3x{trial_s:.0f}s retry...")
        res_retry = _run_once(35.0, True)
        res_retry["initial_attempt"]=res
        return res_retry
    return res


# --------------------------------------------------------------------------- #
# Mode 1 & 2: Gate + Single-Stream Low-Latency Mode (W=1, multi-thread PyTorch)
# --------------------------------------------------------------------------- #
def _linux_os_info() -> dict[str, str]:
    pretty = platform.platform()
    p_rel = Path("/etc/os-release")
    if p_rel.exists():
        for ln in p_rel.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.startswith("PRETTY_NAME="):
                pretty = ln.split("=", 1)[1].strip().strip('"')
                break
    return {"pretty_name": pretty, "kernel": platform.release(), "python": platform.python_version()}


def save_json(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp=path.with_suffix(".tmp")
    with tmp.open("w") as fp:
        json.dump(obj,fp,indent=2,allow_nan=False)
        fp.flush()
        os.fsync(fp.fileno())
    tmp.replace(path)
    if os.environ.get("SFP_BACKUP"):
        import shutil
        archive=Path(os.environ["SFP_BACKUP"])/"checkpoints"
        archive.mkdir(parents=True,exist_ok=True)
        tmp=archive/(path.name+".tmp")
        shutil.copyfile(path,tmp)
        tmp.replace(archive/path.name)

def run_gate_and_single(run_single: bool = False, *, check_only=False) -> None:
    torch.set_grad_enabled(False)
    if check_only:
        topo, idle, rapl = {},dict(total_mean_pkg_w=None),None
        checked=[]
    else:
        rapl = LinuxRapl()
        topo = ec.discover_cpu_topology()
        print(f"Linux Server Topology: {topo}")
        work=OUT_DIR/"single.partial.json"
        boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        prior=json.loads(work.read_text()) if work.exists() else {}
        if prior and prior["boot"]!=boot:
            raise RuntimeError("Previous boot. Archive results and start fresh.")
        idle=prior.get("idle") or measure_idle_power(rapl)
        if not idle["pass_lt_5pct"] or min(idle["windows_w"])<=0:
            save_json(OUT_DIR/f"idle-fail-{time.time_ns()}.json",idle)
            raise RuntimeError("Idle gate FAILED. Quiet system and rerun single.")
    def measure(key,*args,**kw):
        if check_only:
            args[0]()
            checked.append(key)
            print("Functional OK",key)
            return {}
        if key in prior:
            print("[resume] already measured",key)
            return prior[key]
        result=measure_steady_energy_and_latency(*args,**kw)
        prior.update(boot=boot,idle=idle)
        prior[key]=result
        save_json(work, prior)
        if not result["pass_3pct_gate"]:
            print("REVIEW failed repeatability after retry:",key)
            if key=="yolov8n_full_jpeg_plus_nms":
                work.rename(work.with_name(f"gate-fail-{time.time_ns()}.json"))
                raise RuntimeError("Reference gate failed. Check cooling/power before new run.")
        return result
    if not check_only: print(f"Idle Gate: mean={idle['total_mean_pkg_w']:.3f} W, CV={idle['win_cv_pct']:.2f}% -> {'PASS' if idle['pass_lt_5pct'] else 'FAIL'}")

    img_bgr, img_src = ec.load_benchmark_image(REPO)
    lb, meta = ec.letterbox_image(img_bgr, new_shape=640, stride=32, auto=False)
    ok, jpeg_buf = cv2.imencode(".jpg", lb, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    assert ok
    jpeg_bytes = jpeg_buf.tobytes()
    ok85, jpeg85_buf = cv2.imencode(".jpg", lb, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    assert ok85
    jpeg85_bytes = jpeg85_buf.tobytes()

    ym = YOLO(str(REPO / "yolov8n.pt"))
    net = ym.model.to("cpu").eval()
    try:
        net.fuse()
    except Exception:
        pass
    info = ec.discover_ultralytics_split(net)
    x = ec.bgr_to_model_tensor(lb, device="cpu")
    bb = ec.run_ultralytics_backbone(net, x, info)

    c_dense = {l: ec.compress_sfp_tensor(t, tau=0.05, bits=8, per_channel=False) for l, t in bb.items()}
    pkt_dense, _ = ec.serialize_sfp_packet(c_dense, meta["orig_h"], meta["orig_w"], meta["pad_h"], meta["pad_w"], bits=8, per_channel=False, codec="none")
    c_6b = {l: ec.compress_sfp_tensor(t, tau=0.05, bits=6, per_channel=True) for l, t in bb.items()}
    pkt_6b, _ = ec.serialize_sfp_packet(c_6b, meta["orig_h"], meta["orig_w"], meta["pad_h"], meta["pad_w"], bits=6, per_channel=True, codec="zstd", zstd_level=3)
    c_4b = {l: ec.compress_sfp_tensor(t, tau=0.05, bits=4, per_channel=True) for l, t in bb.items()}
    pkt_4b, _ = ec.serialize_sfp_packet(c_4b, meta["orig_h"], meta["orig_w"], meta["pad_h"], meta["pad_w"], bits=4, per_channel=True, codec="zstd", zstd_level=3)

    ohw, phw = (meta["orig_h"], meta["orig_w"]), (meta["pad_h"], meta["pad_w"])

    def fn_full_jpeg():
        dec = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        xt = ec.bgr_to_model_tensor(dec, device="cpu")
        return ec.run_ultralytics_full(net, xt, conf=0.25, iou=0.7, orig_shape=ohw, pad_hw=phw)

    def fn_full_jpeg_q85():
        dec = cv2.imdecode(np.frombuffer(jpeg85_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        xt = ec.bgr_to_model_tensor(dec, device="cpu")
        return ec.run_ultralytics_full(net, xt, conf=0.25, iou=0.7, orig_shape=ohw, pad_hw=phw)

    def fn_sfp_dense():
        rx = ec.deserialize_sfp_packet(pkt_dense, device="cpu")
        return ec.run_ultralytics_neckhead(net, rx["tensors"], info, conf=0.25, iou=0.7, orig_shape=(rx["orig_h"], rx["orig_w"]), pad_hw=(rx["pad_h"], rx["pad_w"]))

    def fn_sfp_6b_zstd():
        rx = ec.deserialize_sfp_packet(pkt_6b, device="cpu")
        return ec.run_ultralytics_neckhead(net, rx["tensors"], info, conf=0.25, iou=0.7, orig_shape=(rx["orig_h"], rx["orig_w"]), pad_hw=(rx["pad_h"], rx["pad_w"]))

    def fn_sfp_4b_zstd():
        rx = ec.deserialize_sfp_packet(pkt_4b, device="cpu")
        return ec.run_ultralytics_neckhead(net, rx["tensors"], info, conf=0.25, iou=0.7, orig_shape=(rx["orig_h"], rx["orig_w"]), pad_hw=(rx["pad_h"], rx["pad_w"]))

    print("\n[Single-Stream W=1] Benchmarking Full YOLOv8n + JPEG Q75 decode + NMS (90 s cold-chassis soak + 3x30 s)...")
    res_full = measure("yolov8n_full_jpeg_plus_nms",
        fn_full_jpeg, rapl, idle["total_mean_pkg_w"], trials=3, trial_s=30.0,
        do_presoak=True, presoak_s=90.0, extra_meta={"jpeg_decode_included": True, "jpeg_quality": 75},
    )

    out: dict[str, Any] = {
        "os": _linux_os_info(),
        "benchmark_image": img_src,
        "topology": topo,
        "torch_num_threads": torch.get_num_threads(),
        "protocol": "Option B+: 90 s cold-chassis soak + individual 35 s PL1 pre-soak + uniform 3x30 s trials + trained AE + direct JPEG Q85",
        "idle": idle,
        "yolov8n_full_jpeg_plus_nms": res_full,
    }

    if run_single:
        print("\n[Single-Stream W=1] Benchmarking Full YOLOv8n + JPEG Q85 decode + NMS (35 s soak + 3x30 s)...")
        out["yolov8n_full_jpeg_q85_plus_nms"] = measure("yolov8n_full_jpeg_q85_plus_nms",
            fn_full_jpeg_q85, rapl, idle["total_mean_pkg_w"], trials=3, trial_s=30.0,
            do_presoak=True, presoak_s=35.0, extra_meta={"jpeg_decode_included": True, "jpeg_quality": 85},
        )
        print("\n[Single-Stream W=1] Benchmarking SFP-Dense-INT8 + dequant + L10-22 + NMS (35 s soak + 3x30 s)...")
        out["yolov8n_sfp_dense_int8"] = measure("yolov8n_sfp_dense_int8",
            fn_sfp_dense, rapl, idle["total_mean_pkg_w"], trials=3, trial_s=30.0,
            do_presoak=True, presoak_s=35.0, extra_meta={"jpeg_decode_included": False},
        )
        print("\n[Single-Stream W=1] Benchmarking SFP-6bPC-zstd + zstd-dec + dequant + L10-22 + NMS (35 s soak + 3x30 s)...")
        out["yolov8n_sfp_6bpc_zstd"] = measure("yolov8n_sfp_6bpc_zstd",
            fn_sfp_6b_zstd, rapl, idle["total_mean_pkg_w"], trials=3, trial_s=30.0,
            do_presoak=True, presoak_s=35.0, extra_meta={"jpeg_decode_included": False},
        )
        print("\n[Single-Stream W=1] Benchmarking SFP-4bPC-zstd + zstd-dec + dequant + L10-22 + NMS (35 s soak + 3x30 s)...")
        out["yolov8n_sfp_4bpc_zstd"] = measure("yolov8n_sfp_4bpc_zstd",
            fn_sfp_4b_zstd, rapl, idle["total_mean_pkg_w"], trials=3, trial_s=30.0,
            do_presoak=True, presoak_s=35.0, extra_meta={"jpeg_decode_included": False},
        )

        # 1. Trained Learned AE (d=1, r=0.5) full server path with EXACT 512-image channel normalization stats!
        from sfp_autoencoder import load_trained_ae_codecs
        ae_d1, ae_stats = load_trained_ae_codecs(REPO, depth=1, ratio=0.5, objective="task", device="cpu")
        z_entries = {}
        for l in bb:
            mu, sd = ae_stats[l]
            z_entries[l] = ec.compress_sfp_tensor(ae_d1[l].encode((bb[l] - mu) / sd), tau=0.0, bits=8, per_channel=False)
        pkt_ae, _ = ec.serialize_sfp_packet(z_entries, meta["orig_h"], meta["orig_w"], meta["pad_h"], meta["pad_w"], bits=8, per_channel=False, codec="zstd", zstd_level=3)

        def fn_ae_server():
            rx = ec.deserialize_sfp_packet(pkt_ae, device="cpu")
            rec = {}
            for l in rx["tensors"]:
                mu, sd = ae_stats[l]
                rec[l] = ae_d1[l].decode(rx["tensors"][l]) * sd + mu
            return ec.run_ultralytics_neckhead(net, rec, info, conf=0.25, iou=0.7, orig_shape=(rx["orig_h"], rx["orig_w"]), pad_hw=(rx["pad_h"], rx["pad_w"]))

        ae_boxes, _, _ = fn_ae_server()
        print(f"\n[Single-Stream W=1] Benchmarking TRAINED Learned AE (d=1, r=0.5, pkt={len(pkt_ae)/1024:.1f} KiB, dets={len(ae_boxes)}) (35 s soak + 3x30 s)...")
        out["yolov8n_learned_ae_d1_server"] = measure("yolov8n_learned_ae_d1_server",
            fn_ae_server, rapl, idle["total_mean_pkg_w"], trials=3, trial_s=30.0,
            do_presoak=True, presoak_s=35.0,
            extra_meta={
                "trained_checkpoint": "weights/ae_v3/ae_task_d1_r05.pt",
                "norm_stats": "weights/ae_v3/ae_task_d1_r05_norm_stats.pt",
                "pkt_kib": round(len(pkt_ae) / 1024.0, 2),
                "verified_dets": int(len(ae_boxes)),
                "jpeg_decode_included": False,
            },
        )

        # 2. YOLOv5nu & YOLO11n single-stream full vs SFP-6bPC-zstd (individual 35 s soak + 3x30 s)
        for key, weights, sp in [("yolov5nu", "yolov5nu.pt", None), ("yolo11n", "yolo11n.pt", None)]:
            m_y = YOLO(str(REPO / weights)).model.to("cpu").eval()
            try: m_y.fuse()
            except Exception: pass
            inf = ec.discover_ultralytics_split(m_y, split_after=sp)
            bb_k = ec.run_ultralytics_backbone(m_y, x, inf)
            c_k = {l: ec.compress_sfp_tensor(t, tau=0.05, bits=6, per_channel=True) for l, t in bb_k.items()}
            p_k, _ = ec.serialize_sfp_packet(c_k, meta["orig_h"], meta["orig_w"], meta["pad_h"], meta["pad_w"], bits=6, per_channel=True, codec="zstd", zstd_level=3)
            print(f"\n[Single-Stream W=1] {key} full vs SFP-6bPC-zstd (35 s soak + 3x30 s each)...")
            out[f"{key}_full"] = measure(f"{key}_full",
                lambda m=m_y: ec.run_ultralytics_full(m, x, conf=0.25, iou=0.7, orig_shape=ohw, pad_hw=phw),
                rapl, idle["total_mean_pkg_w"], trials=3, trial_s=30.0, do_presoak=True, presoak_s=35.0,
                extra_meta={"jpeg_decode_included": False},
            )
            out[f"{key}_sfp_6bpc_zstd"] = measure(f"{key}_sfp_6bpc_zstd",
                lambda m=m_y, pk=p_k, i=inf: ec.run_ultralytics_neckhead(m, ec.deserialize_sfp_packet(pk, device="cpu")["tensors"], i, conf=0.25, iou=0.7, orig_shape=ohw, pad_hw=phw),
                rapl, idle["total_mean_pkg_w"], trials=3, trial_s=30.0, do_presoak=True, presoak_s=35.0,
                extra_meta={"jpeg_decode_included": False},
            )

        # 3. EfficientDet-D0 (native 512) full vs isolated BiFPN+Head server (35 s soak + 3x30 s each)
        try:
            from effdet import create_model
            print("\n[Single-Stream W=1] EfficientDet-D0 (512) full vs SFP-6bPC-zstd server (35 s soak + 3x30 s each)...")
            bench = create_model("tf_efficientdet_d0", bench_task="predict", pretrained=True, image_size=(512, 512)).to("cpu").eval()
            lb512, meta512 = ec.letterbox_image(img_bgr, new_shape=512, stride=128, auto=False)
            mean_ed = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std_ed = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            x512 = (ec.bgr_to_model_tensor(lb512, device="cpu") - mean_ed) / std_ed
            out["effdet_d0_512_full"] = measure("effdet_d0_512_full",
                lambda: bench(x512), rapl, idle["total_mean_pkg_w"], trials=3, trial_s=30.0,
                do_presoak=True, presoak_s=35.0, extra_meta={"jpeg_decode_included": False},
            )
            orig_bb = bench.model.backbone
            feats_ed = list(orig_bb(x512))
            c_ed = {i: ec.compress_sfp_tensor(t, tau=0.05, bits=6, per_channel=True) for i, t in enumerate(feats_ed)}
            p_ed, _ = ec.serialize_sfp_packet(c_ed, meta512["orig_h"], meta512["orig_w"], meta512["pad_h"], meta512["pad_w"], bits=6, per_channel=True, codec="zstd", zstd_level=3)

            class _StubED(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.feats = []
                def forward(self, _x):
                    return list(self.feats)

            stub = _StubED()
            bench.model.backbone = stub
            def fn_ed_srv():
                rx = ec.deserialize_sfp_packet(p_ed, device="cpu")
                stub.feats = [rx["tensors"][i] for i in sorted(rx["tensors"].keys())]
                return bench(x512)
            out["effdet_d0_512_sfp_6bpc_zstd"] = measure("effdet_d0_512_sfp_6bpc_zstd",
                fn_ed_srv, rapl, idle["total_mean_pkg_w"], trials=3, trial_s=30.0,
                do_presoak=True, presoak_s=35.0, extra_meta={"jpeg_decode_included": False},
            )
            bench.model.backbone = orig_bb
            del bench
        except Exception as e:
            out["effdet_d0_512_error"] = str(e)

        # 4. Faster R-CNN-MobileNetV3-Large-FPN (nat. 800 & ctrl. 640) full vs isolated server (35 s soak + 3x30 s each)
        try:
            import torchvision.models.detection as tv_det
            for tag_tv, ov640 in [("mnv3_fpn_800", False), ("mnv3_fpn_640", True)]:
                print(f"\n[Single-Stream W=1] {tag_tv} full vs SFP-6bPC-zstd server (35 s soak + 3x30 s each)...")
                tv = tv_det.fasterrcnn_mobilenet_v3_large_fpn(weights="DEFAULT").to("cpu").eval()
                if ov640:
                    tv.transform.min_size = (640,)
                    tv.transform.max_size = 640
                    x_tv = torch.from_numpy(lb[..., ::-1].copy().transpose(2, 0, 1)).float().div_(255.0)
                else:
                    x_tv = torch.from_numpy(img_bgr[..., ::-1].copy().transpose(2, 0, 1)).float().div_(255.0)
                out[f"{tag_tv}_full"] = measure(f"{tag_tv}_full",
                    lambda m=tv, xt=x_tv: m([xt]), rapl, idle["total_mean_pkg_w"], trials=3, trial_s=30.0,
                    do_presoak=True, presoak_s=35.0, extra_meta={"jpeg_decode_included": False},
                )
                imgs_t, _ = tv.transform([x_tv], None)
                orig_body = tv.backbone.body
                raw_od = orig_body(imgs_t.tensors)
                keys_od = list(raw_od.keys())
                c_tv = {i: ec.compress_sfp_tensor(raw_od[k], tau=0.05, bits=6, per_channel=True) for i, k in enumerate(keys_od)}
                p_tv, _ = ec.serialize_sfp_packet(c_tv, meta["orig_h"], meta["orig_w"], meta["pad_h"], meta["pad_w"], bits=6, per_channel=True, codec="zstd", zstd_level=3)

                class _StubBody(torch.nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.od = None
                    def forward(self, _x):
                        return self.od

                sb = _StubBody()
                tv.backbone.body = sb
                od_type = type(raw_od)
                def fn_tv_srv(m=tv, xt=x_tv, pt=p_tv, s_b=sb, ks=keys_od, odt=od_type):
                    rx = ec.deserialize_sfp_packet(pt, device="cpu")
                    s_b.od = odt((k, rx["tensors"][i]) for i, k in enumerate(ks))
                    return m([xt])
                out[f"{tag_tv}_sfp_6bpc_zstd"] = measure(f"{tag_tv}_sfp_6bpc_zstd",
                    fn_tv_srv, rapl, idle["total_mean_pkg_w"], trials=3, trial_s=30.0,
                    do_presoak=True, presoak_s=35.0, extra_meta={"jpeg_decode_included": False},
                )
                tv.backbone.body = orig_body
                del tv
        except Exception as e:
            out["mnv3_fpn_error"] = str(e)

    if check_only:
        if len(set(checked))!=16 or not len(ae_boxes):
            raise RuntimeError(str({k:v for k,v in out.items() if k.endswith("_error")})+str(checked))
        print("ALL 16 FUNCTIONAL PATHS OK. No timings or energy recorded.")
        return
    if run_single:
        out["failed_workloads"]=[k for k,v in out.items() if isinstance(v,dict) and v.get("pass_3pct_gate")==False]
        for key in list(out):
            if key.endswith("_error"):
                print("MISSING", key, out[key])
    tag = "single" if run_single else "gate"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / f"b5_ubuntu_{tag}.json"
    save_json(p,out)
    print(f"\n[saved] {p}")


# --------------------------------------------------------------------------- #
# Mode 3: Multi-Camera Concurrent Scalability (W=4 P-core & W=8 4P+4E, R4.10)
# --------------------------------------------------------------------------- #
def _worker_proc(
    worker_id: int,
    core_id: int,
    pipeline_mode: str,
    in_q: mp.Queue,
    out_q: mp.Queue,
    ready_ev: mp.Event,
    warm, warmed,
) -> None:
    """Dedicated pinned single-thread worker process (OMP_NUM_THREADS=1, torch_threads=1)."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    ec.pin_process_to_cpus([core_id])
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)

    net = YOLO(str(REPO / "yolov8n.pt")).model.to("cpu").eval()
    try:
        net.fuse()
    except Exception:
        pass
    info = ec.discover_ultralytics_split(net)

    # Warmup 5 passes inside pinned worker
    dummy = torch.zeros(1, 3, 640, 640)
    for _ in range(3):
        ec.run_ultralytics_full(net, dummy, conf=0.25, iou=0.7)
    if os.sched_getaffinity(0)!={core_id}: raise RuntimeError("Affinity failed")
    ready_ev.set()

    while True:
        if warm.is_set():
            start=time.monotonic()
            while warm.is_set():
                ec.run_ultralytics_full(net,dummy,conf=0.25,iou=0.7)
                if time.monotonic()-start>=35: warmed.set()
            warmed.clear()
        try: item=in_q.get(timeout=0.1)
        except queue.Empty: continue
        if item is None:
            break
        seq_id, enqueue_t, payload_bytes = item
        t_start = time.perf_counter()
        q_delay_ms = (t_start - enqueue_t) * 1000.0

        if pipeline_mode == "full_jpeg":
            t_d0 = time.perf_counter()
            dec = cv2.imdecode(np.frombuffer(payload_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            xt = ec.bgr_to_model_tensor(dec, device="cpu")
            t_d1 = time.perf_counter()
            ec.run_ultralytics_full(net, xt, conf=0.25, iou=0.7)
            t_end = time.perf_counter()
        else:
            t_d0 = time.perf_counter()
            rx = ec.deserialize_sfp_packet(payload_bytes, device="cpu")
            t_d1 = time.perf_counter()
            ec.run_ultralytics_neckhead(net, rx["tensors"], info, conf=0.25, iou=0.7, orig_shape=(rx["orig_h"], rx["orig_w"]), pad_hw=(rx["pad_h"], rx["pad_w"]))
            t_end = time.perf_counter()

        out_q.put((
            seq_id,
            worker_id,
            q_delay_ms,
            (t_d1 - t_d0) * 1000.0,   # decode/dequant ms
            (t_end - t_d1) * 1000.0,  # DNN+NMS ms
            (t_end - enqueue_t) * 1000.0,  # total server time incl queue
        ))


def run_multicam_profile(
    profile_name: str,
    core_ids: list[int],
    pipeline_mode: str,
    payload_bytes: bytes,
    k_values: list[int],
    fps_per_cam: float = 1.0,
    duration_s: float = 20.0,
    sla_ms: float = 500.0,
    idle_w: float = 0.0,
    stop_after_drop_pct: float | None = None,
) -> list[dict[str, Any]]:
    """Run real local TCP loopback ingestion + W pinned worker processes across K concurrent cameras."""
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    ctx = mp.get_context("spawn")
    in_q: mp.Queue = ctx.Queue(maxsize=256)
    out_q: mp.Queue = ctx.Queue()
    workers = []
    ready_evs = []
    warm=ctx.Event()
    warmed=[]
    for wid, cid in enumerate(core_ids):
        ev = ctx.Event()
        warmed.append(ctx.Event())
        p = ctx.Process(target=_worker_proc, args=(wid, cid, pipeline_mode, in_q, out_q, ev, warm, warmed[-1]))
        p.daemon=True
        p.start()
        workers.append(p)
        ready_evs.append(ev)
    def shutdown():
        for proc in workers:
            if proc.is_alive(): proc.terminate()
        for proc in workers: proc.join(timeout=3)
    deadline=time.monotonic()+180
    try:
        for ev in ready_evs:
            while not ev.wait(1):
                if time.monotonic()>deadline or any(not p.is_alive() for p in workers):
                    raise RuntimeError("Worker startup failed. Check RAM, dependencies and CPU pinning.")
    except BaseException:
        shutdown()
        raise

    print(f"\n[MultiCam] profile={profile_name} (cores={core_ids}) | mode={pipeline_mode} | payload={len(payload_bytes)/1024:.1f} KiB")
    rows = []
    proc_self = psutil.Process()
    rapl = None
    try:
        rapl = LinuxRapl()
    except Exception:
        rapl = None

    try:
        if rapl is None: raise RuntimeError("RAPL unavailable")
        for k_cams in k_values:
            partial=OUT_DIR/f"{profile_name}-{pipeline_mode}-{k_cams}.partial.json"
            trials=json.loads(partial.read_text()) if partial.exists() else []
            if trials and any(t["duration_s"]!=duration_s for t in trials):
                raise RuntimeError("Duration changed within session")
            if len(trials)<3:
                print(f"[K={k_cams}] 35 s continuous pinned inference pre-soak")
                warm.set()
                if not all(e.wait(65) for e in warmed):
                    raise RuntimeError("Worker soak timeout")
                warm.clear()
                deadline=time.monotonic()+5
                while any(e.is_set() for e in warmed):
                    if time.monotonic()>deadline: raise RuntimeError("Worker failed to exit warmup")
                    time.sleep(.005)
            for trial in range(len(trials),3):
                if not all(p.is_alive() for p in workers): raise RuntimeError("Lost worker")
                print(f"K={k_cams} trial {trial+1}/3")
                # Flush any lingering records before starting this K
                while True:
                    try:
                        out_q.get_nowait()
                    except queue.Empty:
                        break
                # Start real asyncio loopback TCP server that ingests K concurrent camera connections
                received_count = [0]
                dropped_count = [0]
                io_latencies_ms: list[float] = []

                async def _run_k_session():
                    async def handle_cam(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
                        try:
                            while True:
                                hdr = await reader.readexactly(12)
                                seq_id, plen = struct.unpack("<II", hdr[:8])
                                t_io0 = time.perf_counter()
                                body = await reader.readexactly(plen)
                                io_latencies_ms.append((time.perf_counter() - t_io0) * 1000.0)
                                try:
                                    in_q.put_nowait((seq_id, time.perf_counter(), body))
                                    received_count[0] += 1
                                except queue.Full:
                                    dropped_count[0] += 1
                        except (asyncio.IncompleteReadError, ConnectionResetError):
                            pass
                        finally:
                            writer.close()

                    server = await asyncio.start_server(handle_cam, "127.0.0.1", 0)
                    port = server.sockets[0].getsockname()[1]

                    async def cam_client(cam_idx: int):
                        reader, writer = await asyncio.open_connection("127.0.0.1", port)
                        # Stagger initial phase uniformly across 1/fps_per_cam
                        interval = 1.0 / fps_per_cam
                        await asyncio.sleep((cam_idx / float(k_cams)) * interval)
                        t_end = time.perf_counter() + duration_s
                        f_idx = 0
                        frame_msg = struct.pack("<III", 0, len(payload_bytes), 0) + payload_bytes
                        while f_idx < int(duration_s * fps_per_cam):
                            t_tick = time.perf_counter()
                            writer.write(frame_msg)
                            await writer.drain()
                            f_idx += 1
                            rem = interval - (time.perf_counter() - t_tick)
                            if rem > 0:
                                await asyncio.sleep(rem)
                        writer.close()
                        await writer.wait_closed()

                    async with server:
                        await asyncio.gather(*[cam_client(c) for c in range(k_cams)])
                        # Allow workers short drain window (up to 3 s) + brief settle for in-flight frames
                        t_drain = time.perf_counter()
                        while not in_q.empty() and (time.perf_counter() - t_drain) < 20.0:
                            await asyncio.sleep(0.05)
                        await asyncio.sleep(0.25)

                psutil.cpu_percent(interval=None)
                p_rapl0 = rapl.read_point() if rapl else None
                t_wall0 = time.perf_counter()
                asyncio.run(_run_k_session())
                t_wall = time.perf_counter() - t_wall0
                rapl_d = rapl.delta_joules(p_rapl0, rapl.read_point()) if (rapl and p_rapl0) else None
                cpu_pct = psutil.cpu_percent(interval=None)

                # Allow the multiprocessing feeder to finish writing already timed results.
                done_records=[]
                end_wait=time.monotonic()+6
                while len(done_records)<received_count[0]:
                    try: done_records.append(out_q.get(timeout=.25))
                    except queue.Empty:
                        if time.monotonic()>end_wait:
                            raise RuntimeError("Worker did not return complete records. Repeat fine.")
                # Drain any leftover unserved frames in in_q (count as dropped on overload)
                leftover = 0
                while True:
                    try:
                        in_q.get_nowait()
                        leftover += 1
                    except queue.Empty:
                        break

                rss_tot_mb = proc_self.memory_info().rss / (1024 * 1024)
                for p in workers:
                    try:
                        rss_tot_mb += psutil.Process(p.pid).memory_info().rss / (1024 * 1024)
                    except Exception:
                        pass

                n_done = len(done_records)
                q_ms = [r[2] for r in done_records] or [0.0]
                dec_ms = [r[3] for r in done_records] or [0.0]
                dnn_ms = [r[4] for r in done_records] or [0.0]
                tot_ms = [r[5] for r in done_records] or [0.0]
                sla_ok = sum(1 for t in tot_ms if t <= sla_ms)
                total_submitted = received_count[0] + dropped_count[0]
                sla_drop_pct = (1.0 - sla_ok / max(1, total_submitted)) * 100.0

                row = {
                    "profile": profile_name,
                    "workers": len(core_ids),
                    "mode": pipeline_mode,
                    "K_cameras": k_cams,
                    "fps_per_cam": fps_per_cam,
                    "submitted_frames": total_submitted,
                    "completed_frames": n_done,
                    "queue_overflow_drops": dropped_count[0] + leftover,
                    "wall_s": round(t_wall, 3),
                    "achieved_fps": round(n_done / max(1e-6, t_wall), 2),
                    "tcp_io_mean_ms": round(float(np.mean(io_latencies_ms)) if io_latencies_ms else 0.0, 2),
                    "decode_dequant_mean_ms": round(float(np.mean(dec_ms)), 2),
                    "dnn_nms_mean_ms": round(float(np.mean(dnn_ms)), 2),
                    "queue_delay_mean_ms": round(float(np.mean(q_ms)), 2),
                    "queue_delay_p95_ms": round(float(np.percentile(q_ms, 95)), 2),
                    "queue_delay_p99_ms": round(float(np.percentile(q_ms, 99)), 2),
                    "server_total_mean_ms": round(float(np.mean(tot_ms)), 2),
                    "server_total_p95_ms": round(float(np.percentile(tot_ms, 95)), 2),
                    "server_total_p99_ms": round(float(np.percentile(tot_ms, 99)), 2),
                    "sla_500ms_drop_pct": round(sla_drop_pct, 2),
                    "cpu_util_pct": round(cpu_pct, 1),
                    "total_rss_mb": round(rss_tot_mb, 1),
                    "pkg_watts": round(rapl_d["pkg_watts"], 2) if rapl_d else None,
                    "pkg_total_j_per_frame": round(rapl_d["pkg_joules"] / max(1, n_done), 4) if rapl_d else None,
                }
                if n_done<1 or total_submitted!=int(k_cams*duration_s) or n_done>total_submitted or not all(p.is_alive() for p in workers):
                    raise RuntimeError(f"Incomplete K={k_cams}: {n_done} done, {total_submitted} submitted. Repeat fine.")
                row.update(duration_s=duration_s,trial=trial+1,presoak_s=35,
                           dyn_j_per_frame=(rapl_d["pkg_joules"]-idle_w*t_wall)/n_done)
                trials.append(row)
                save_json(partial,trials)
            row=dict(trials[0])
            for key in row:
                if isinstance(row[key],float): row[key]=statistics.mean(t[key] for t in trials)
            for key in ("submitted_frames","completed_frames","queue_overflow_drops"):
                row[key]=sum(t[key] for t in trials)
            row.pop("trial")
            row["trials"]=trials
            row["sd_dyn_j_per_frame"]=statistics.stdev(t["dyn_j_per_frame"] for t in trials)
            row["sla_500ms_drop_pct"]=max(t["sla_500ms_drop_pct"] for t in trials)
            row["aggregation"]="means of 3 independent sessions, counts summed, worst SLA drop"
            rows.append(row)
            print(
                f"  K={k_cams:2d} | fps={row['achieved_fps']:5.1f} | "
                f"q_p95={row['queue_delay_p95_ms']:6.1f}ms | tot_p95={row['server_total_p95_ms']:6.1f}ms | "
                f"dec={row['decode_dequant_mean_ms']:4.1f}ms dnn={row['dnn_nms_mean_ms']:5.1f}ms | "
                f"SLA_drop={row['sla_500ms_drop_pct']:5.1f}% | RSS={row['total_rss_mb']:6.0f}MB"
            )
            if stop_after_drop_pct is not None and row["sla_500ms_drop_pct"] >= stop_after_drop_pct:
                print(f"  [early-stop] SLA_drop {row['sla_500ms_drop_pct']:.1f}% >= {stop_after_drop_pct:.1f}% ceiling crossed.")
                break
    finally:
        in_q.cancel_join_thread()
        shutdown()
    return rows


def _resolve_idle_w(rapl_s: LinuxRapl | None) -> float | None:
    p_s = OUT_DIR / "b5_ubuntu_single.json"
    if p_s.exists():
        try:
            return float(json.loads(p_s.read_text(encoding="utf-8"))["idle"]["total_mean_pkg_w"])
        except Exception:
            pass
    if rapl_s is not None:
        return float(measure_idle_power(rapl_s)["total_mean_pkg_w"])
    return None


def run_multicam_suite(k_values: list[int], duration_s: float, fine_grid: bool = False) -> None:
    torch.set_grad_enabled(False)
    topo = ec.discover_cpu_topology()
    p_cores = topo["p_core_logical_ids"]
    all_phys = topo["physical_core_logical_ids"]
    print(f"Discovered topology: P-cores={p_cores}, All physical={all_phys}")

    img_bgr, img_src = ec.load_benchmark_image(REPO)
    lb, meta = ec.letterbox_image(img_bgr, new_shape=640, stride=32, auto=False)
    _, jbuf = cv2.imencode(".jpg", lb, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    jpeg_bytes = jbuf.tobytes()

    net = YOLO(str(REPO / "yolov8n.pt")).model.to("cpu").eval()
    try:
        net.fuse()
    except Exception:
        pass
    info = ec.discover_ultralytics_split(net)
    x_soak = ec.bgr_to_model_tensor(lb)
    bb = ec.run_ultralytics_backbone(net, x_soak, info)
    c6 = {l: ec.compress_sfp_tensor(t, tau=0.05, bits=6, per_channel=True) for l, t in bb.items()}
    sfp_bytes, _ = ec.serialize_sfp_packet(c6, meta["orig_h"], meta["orig_w"], meta["pad_h"], meta["pad_w"], bits=6, per_channel=True, codec="zstd", zstd_level=3)
    try:
        rapl_s = LinuxRapl()
    except Exception:
        raise
    idle_pkg_w = _resolve_idle_w(rapl_s)
    print(f"\n[MultiCam Rule-1 Pre-Soak] idle_pkg_w={idle_pkg_w} W; burning past 28 s PL2 turbo window...")
    pl1_presoak(lambda: ec.run_ultralytics_full(net, x_soak, conf=0.25, iou=0.7), rapl_s, soak_s=35.0)
    del net

    all_rows = []
    if fine_grid:
        fine_specs = [
            ("W4_Pcores", p_cores[:4], "full_jpeg", jpeg_bytes, [24, 26, 28, 30, 32]),
            ("W4_Pcores", p_cores[:4], "sfp_6bpc_zstd", sfp_bytes, [24, 48, 50, 52, 54, 56, 60]),
        ]
        if len(all_phys) > len(p_cores):
            fine_specs.extend([
                ("W8_4P4E", all_phys[:8], "full_jpeg", jpeg_bytes, [32, 34, 36, 38, 40, 44]),
                ("W8_4P4E", all_phys[:8], "sfp_6bpc_zstd", sfp_bytes, [32, 64, 68, 72, 76, 80, 88, 96]),
            ])
        for pname, cores, mode_name, pbytes, k_list in fine_specs:
            all_rows.extend(run_multicam_profile(
                pname, cores, mode_name, pbytes, k_list,
                fps_per_cam=1.0, duration_s=duration_s, idle_w=idle_pkg_w, stop_after_drop_pct=25.0,
            ))
        out_name = "b5_ubuntu_multicam_fine.json"
    else:
        profiles = [("W4_Pcores", p_cores[:4])]
        if len(all_phys) > len(p_cores):
            profiles.append(("W8_4P4E", all_phys[:8]))
        for pname, cores in profiles:
            for mode_name, pbytes in [("full_jpeg", jpeg_bytes), ("sfp_6bpc_zstd", sfp_bytes)]:
                all_rows.extend(run_multicam_profile(pname, cores, mode_name, pbytes, k_values, fps_per_cam=1.0, duration_s=duration_s))
        out_name = "b5_ubuntu_multicam.json"

    out = {
        "os": _linux_os_info(),
        "topology": topo,
        "idle_pkg_w": round(idle_pkg_w, 4) if idle_pkg_w is not None else None,
        "fine_grid": fine_grid,
        "k_values": k_values if not fine_grid else "adaptive_fine_grid",
        "duration_s": duration_s,
        "rows": all_rows,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / out_name
    save_json(p,out)
    print(f"\n[saved] {p}")


# --------------------------------------------------------------------------- #
# Mode 4: Live HIL TCP / TLS 1.3 Server Endpoint for Pi 5 (R4.8, R4.9, R4.11)
# --------------------------------------------------------------------------- #
def _build_tls_context(cert_file: str | None, key_file: str | None) -> ssl.SSLContext:
    import subprocess
    import tempfile
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    if not cert_file or not key_file:
        tmpd = Path(tempfile.mkdtemp(prefix="bplus-"))
        cert_file = str(tmpd / "sfp_hil_cert.pem")
        key_file = str(tmpd / "sfp_hil_key.pem")
        if not (Path(cert_file).exists() and Path(key_file).exists()):
            subprocess.check_call([
                "openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
                "-keyout", key_file, "-out", cert_file, "-days", "7", "-nodes", "-subj", "/CN=sfp-hil-server"
            ])
    ctx.load_cert_chain(certfile=cert_file, keyfile=key_file)
    return ctx


def _serve_hil_endpoint(net, info, port: int, ctx: ssl.SSLContext | None, lock: threading.Lock) -> None:
    torch.set_grad_enabled(False)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("0.0.0.0", port))
    sock.listen(8)
    print(f"[HIL Server] Listening on 0.0.0.0:{port} (TLS 1.3={ctx is not None})...")

    def _recv_exact(conn, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = conn.recv(n - len(buf))
            if not chunk:
                return None
            buf.extend(chunk)
        return bytes(buf)

    while True:
        raw_conn, addr = sock.accept()
        raw_conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        raw_conn.settimeout(45)
        try: conn = ctx.wrap_socket(raw_conn, server_side=True) if ctx else raw_conn
        except OSError as exc:
            raw_conn.close()
            print("Handshake failed",exc)
            continue
        print(f"  [connect port={port} tls={ctx is not None}] {addr}")
        try:
            while True:
                hdr = _recv_exact(conn, 8)
                if not hdr:
                    break
                msg_type, plen = struct.unpack("<II", hdr)
                body = _recv_exact(conn, plen)
                if body is None:
                    break
                t0 = time.perf_counter()
                n_dets = 0
                with lock:
                    if msg_type == 1:
                        rx = ec.deserialize_sfp_packet(body, device="cpu")
                        boxes, _, _ = ec.run_ultralytics_neckhead(net, rx["tensors"], info, conf=0.25, iou=0.7, orig_shape=(rx["orig_h"], rx["orig_w"]), pad_hw=(rx["pad_h"], rx["pad_w"]))
                        n_dets = len(boxes)
                    elif msg_type == 2:
                        dec = cv2.imdecode(np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_COLOR)
                        h0, w0 = dec.shape[:2]
                        boxes, _, _ = ec.run_ultralytics_full(net, ec.bgr_to_model_tensor(dec, device="cpu"), conf=0.25, iou=0.7, orig_shape=(h0, w0), pad_hw=(0, 0))
                        n_dets = len(boxes)
                    elif msg_type == 3:
                        n_dets = len(json.loads(body.decode("utf-8")).get("dets", []))
                srv_ms = (time.perf_counter() - t0) * 1000.0
                conn.sendall(struct.pack("<If", n_dets, srv_ms))
        except Exception as e:
            print(f"  [disconnect port={port}] {addr}: {e}")
        finally:
            conn.close()


def run_hil_server(port: int, use_tls: bool, cert_file: str | None, key_file: str | None) -> None:
    torch.set_grad_enabled(False)
    net = YOLO(str(REPO / "yolov8n.pt")).model.to("cpu").eval()
    try:
        net.fuse()
    except Exception:
        pass
    info = ec.discover_ultralytics_split(net)
    ctx = _build_tls_context(cert_file, key_file) if use_tls else None
    _serve_hil_endpoint(net, info, port, ctx, threading.Lock())


def run_hil_dual(plain_port: int, tls_port: int, cert_file: str | None, key_file: str | None) -> None:
    """Simultaneously serve plain TCP (plain_port) and TLS 1.3 (tls_port) for matched alternating comparisons."""
    torch.set_grad_enabled(False)
    net = YOLO(str(REPO / "yolov8n.pt")).model.to("cpu").eval()
    try:
        net.fuse()
    except Exception:
        pass
    info = ec.discover_ultralytics_split(net)
    pl1_presoak(lambda: ec.run_ultralytics_full(net, torch.zeros(1,3,640,640),conf=0.25,iou=0.7),soak_s=35)
    # Warmup inference path cleanly before clients connect
    dummy = torch.zeros(1, 3, 640, 640)
    for _ in range(5):
        ec.run_ultralytics_full(net, dummy, conf=0.25, iou=0.7)
    ctx = _build_tls_context(cert_file, key_file)
    lock = threading.Lock()
    t_plain = threading.Thread(target=_serve_hil_endpoint, args=(net, info, plain_port, None, lock), daemon=True)
    t_tls = threading.Thread(target=_serve_hil_endpoint, args=(net, info, tls_port, ctx, lock), daemon=True)
    t_plain.start()
    t_tls.start()
    time.sleep(1)
    if not (t_plain.is_alive() and t_tls.is_alive()): raise RuntimeError("Port in use")
    print(f"[HIL Dual Ready] Plain TCP :{plain_port} + TLS 1.3 :{tls_port}. Press Ctrl+C when Pi 5 tests complete.")
    try:
        while t_plain.is_alive() and t_tls.is_alive():
            time.sleep(1.0)
        raise RuntimeError("HIL listener exited")
    except KeyboardInterrupt:
        print("\n[HIL Dual] Shutting down cleanly.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gate", "single", "multicam", "multicam-fine", "hil-server", "hil-dual"], required=True)
    ap.add_argument("--k-values", nargs="+", type=int, default=[1, 2, 4, 8, 12, 16, 24, 32, 48, 64])
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--port", type=int, default=65432)
    ap.add_argument("--plain-port", type=int, default=65432)
    ap.add_argument("--tls-port", type=int, default=65433)
    ap.add_argument("--tls", action="store_true")
    ap.add_argument("--cert", type=str, default=None)
    ap.add_argument("--key", type=str, default=None)
    args = ap.parse_args()

    if args.mode == "gate":
        run_gate_and_single(run_single=False)
    elif args.mode == "single":
        run_gate_and_single(run_single=True)
    elif args.mode == "multicam":
        run_multicam_suite(args.k_values, args.duration, fine_grid=False)
    elif args.mode == "multicam-fine":
        if args.duration<30: raise ValueError("Use --duration 30")
        run_multicam_suite(args.k_values, args.duration, fine_grid=True)
    elif args.mode == "hil-server":
        run_hil_server(args.port, args.tls, args.cert, args.key)
    elif args.mode == "hil-dual":
        run_hil_dual(args.plain_port, args.tls_port, args.cert, args.key)


if __name__ == "__main__":
    main()
