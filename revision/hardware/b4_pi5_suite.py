#!/usr/bin/env python3
"""
b4_pi5_suite.py — Raspberry Pi 5 On-Device 5-Constraint, PMIC Energy & Live HIL Suite (B4)
===========================================================================================
Obeys AGENTS.md Rules 3, 4, and 7:
  1. --mode compute
       Measures matched 640x640 edge backbone + SFP compress + serialize latency (mean/SD/p95/p99),
       peak RSS RAM, and CPU temp across ALL 5 lightweight FPN/BiFPN detectors (YOLOv8n, YOLOv5nu,
       YOLO11n, EfficientDet-D0 [512 & 640], Faster R-CNN-MobileNetV3-FPN [640 & 800]), PLUS
       SFP-Dense-INT8 vs SFP-6bPC-zstd vs SFP-6bPC-Pack vs SFP-6bPC-LZMA vs JPEG vs Learned AE
       (depth 1/2/3), reconciling Round-1's 202.8 ms vs 316 ms discrepancy at matched 640x640!
  2. --mode energy --profile stock|throttled
       Reads Raspberry Pi 5 on-board PMIC (vcgencmd pmic_read_adc, summing V*I over rails)
       across 3 independent trials of N=100 frames (idle-subtracted J/frame) for:
       Full YOLOv8n + JSON, SFP-Dense-INT8, SFP-6bPC-zstd, JPEG Q75, Learned AE (d=1, r=0.5).
  3. --mode hil --server <IP> --port 65432 [--tls]
       Runs live Pi 5 -> Ubuntu Server TCP/TLS 1.3 benchmarks:
         (a) Bandwidth crossover & E2E timing (run under tc/netem B in {1,5,10,30,100,500} Mbps)
         (b) TLS 1.3 AEAD overhead vs plain TCP
         (c) Periodic 2-5 s intermittent connectivity blackouts comparing LIFO fresh-frame drop
             vs deep TCP bufferbloat stall recovery (Rule 7 & R4.8)!

Outputs: pi5_results_from_pi/b4_pi5_<mode>_<profile>.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import socket
import ssl
import statistics
import struct
import subprocess
import threading
import time
from typing import Any

import cv2
import numpy as np
import psutil
import torch
from ultralytics import YOLO

import eval_core as ec
from sfp_autoencoder import build_codecs, load_trained_ae_codecs

REPO = Path(__file__).resolve().parent
OUT_DIR = REPO / "pi5_results_from_pi"


def read_pi_temp_c() -> float:
    try:
        out = subprocess.check_output(["vcgencmd", "measure_temp"], text=True, timeout=2)
        m = re.search(r"([0-9.]+)", out)
        return float(m.group(1)) if m else -1.0
    except Exception:
        return -1.0


def read_pi_pmic_watts() -> float:
    """Sum V*I over all paired rails from vcgencmd pmic_read_adc."""
    out = subprocess.check_output(["vcgencmd", "pmic_read_adc"], text=True, timeout=2)
    cur: dict[str, float] = {}
    volt: dict[str, float] = {}
    for line in out.splitlines():
        mc = re.search(r"(\S+)_A\s+current\(\d+\)=([0-9.]+)A", line)
        if mc:
            cur[mc.group(1)] = float(mc.group(2))
        mv = re.search(r"(\S+)_V\s+volt\(\d+\)=([0-9.]+)V", line)
        if mv:
            volt[mv.group(1)] = float(mv.group(2))
    total_w = 0.0
    for rail, amps in cur.items():
        if rail in volt:
            total_w += amps * volt[rail]
    return total_w


def _time_op(fn, warmup: int = 10, iters: int = 50) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    lats = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        lats.append((time.perf_counter() - t0) * 1000.0)
    return {
        "iters": iters,
        "mean_ms": round(float(np.mean(lats)), 2),
        "sd_ms": round(float(np.std(lats, ddof=1)), 2),
        "p95_ms": round(float(np.percentile(lats, 95)), 2),
        "p99_ms": round(float(np.percentile(lats, 99)), 2),
    }


def run_compute_mode(profile: str, iters: int) -> None:
    torch.set_grad_enabled(False)
    img_bgr, img_src = ec.load_benchmark_image(REPO)
    lb640, meta640 = ec.letterbox_image(img_bgr, new_shape=640, stride=32, auto=False)
    x640 = ec.bgr_to_model_tensor(lb640, device="cpu")
    ohw, phw = (meta640["orig_h"], meta640["orig_w"]), (meta640["pad_h"], meta640["pad_w"])

    out: dict[str, Any] = {
        "profile": profile,
        "input_geometry": "Matched canonical 640x640 (plus native 512 for EffDet-D0)",
        "temp_start_c": read_pi_temp_c(),
        "detectors": {},
        "compression_operators": {},
    }

    # 1. YOLO detectors (YOLOv8n, YOLOv5nu, YOLO11n)
    for key, w, sp in [("yolov8n", "yolov8n.pt", None), ("yolov5nu", "yolov5nu.pt", None), ("yolo11n", "yolo11n.pt", None)]:
        print(f"  [Pi5 Compute] {key} (640x640)...")
        net = YOLO(str(REPO / w)).model.to("cpu").eval()
        try: net.fuse()
        except Exception: pass
        info = ec.discover_ultralytics_split(net, split_after=sp)
        rss_mb = psutil.Process().memory_info().rss / (1024 * 1024)
        t_full = _time_op(lambda: ec.run_ultralytics_full(net, x640, conf=0.25, iou=0.7, orig_shape=ohw, pad_hw=phw), warmup=5, iters=iters)
        t_bb = _time_op(lambda: ec.run_ultralytics_backbone(net, x640, info), warmup=5, iters=iters)

        def _sfp_6b_e2e():
            bb = ec.run_ultralytics_backbone(net, x640, info)
            c6 = {l: ec.compress_sfp_tensor(t, tau=0.05, bits=6, per_channel=True) for l, t in bb.items()}
            return ec.serialize_sfp_packet(c6, meta640["orig_h"], meta640["orig_w"], meta640["pad_h"], meta640["pad_w"], bits=6, per_channel=True, codec="zstd", zstd_level=3)

        t_edge_6b = _time_op(_sfp_6b_e2e, warmup=5, iters=iters)
        out["detectors"][key] = {
            "rss_mb": round(rss_mb, 1),
            "full_detector_plus_nms": t_full,
            "backbone_only": t_bb,
            "edge_backbone_plus_6bpc_zstd": t_edge_6b,
        }
        print(f"    full={t_full['mean_ms']} ms | bb={t_bb['mean_ms']} ms | edge+6b-zstd={t_edge_6b['mean_ms']} ms | RSS={rss_mb:.0f} MB")

        if key == "yolov8n":
            bb_cached = ec.run_ultralytics_backbone(net, x640, info)
            # Isolated compression operator micro-benchmarks (R4.5 & R4.9)
            def _op_dense():
                c = {l: ec.compress_sfp_tensor(t, tau=0.05, bits=8, per_channel=False) for l, t in bb_cached.items()}
                return ec.serialize_sfp_packet(c, meta640["orig_h"], meta640["orig_w"], meta640["pad_h"], meta640["pad_w"], bits=8, per_channel=False, codec="none")
            def _op_6b_zstd():
                c = {l: ec.compress_sfp_tensor(t, tau=0.05, bits=6, per_channel=True) for l, t in bb_cached.items()}
                return ec.serialize_sfp_packet(c, meta640["orig_h"], meta640["orig_w"], meta640["pad_h"], meta640["pad_w"], bits=6, per_channel=True, codec="zstd", zstd_level=3)
            def _op_6b_pack():
                c = {l: ec.compress_sfp_tensor(t, tau=0.05, bits=6, per_channel=True) for l, t in bb_cached.items()}
                return ec.serialize_sfp_packet(c, meta640["orig_h"], meta640["orig_w"], meta640["pad_h"], meta640["pad_w"], bits=6, per_channel=True, codec="none", bitpack=True)
            def _op_6b_lzma():
                c = {l: ec.compress_sfp_tensor(t, tau=0.05, bits=6, per_channel=True) for l, t in bb_cached.items()}
                return ec.serialize_sfp_packet(c, meta640["orig_h"], meta640["orig_w"], meta640["pad_h"], meta640["pad_w"], bits=6, per_channel=True, codec="lzma", bitpack=False)
            def _op_jpeg():
                return cv2.imencode(".jpg", lb640, [int(cv2.IMWRITE_JPEG_QUALITY), 75])

            out["compression_operators"]["sfp_dense_int8"] = _time_op(_op_dense, warmup=10, iters=100)
            out["compression_operators"]["sfp_6bpc_zstd"] = _time_op(_op_6b_zstd, warmup=10, iters=100)
            out["compression_operators"]["sfp_6bpc_pack"] = _time_op(_op_6b_pack, warmup=10, iters=100)
            out["compression_operators"]["sfp_6bpc_lzma"] = _time_op(_op_6b_lzma, warmup=2, iters=15)
            out["compression_operators"]["jpeg_q75"] = _time_op(_op_jpeg, warmup=10, iters=200)

            for depth in (1, 2, 3):
                codecs, nstats = load_trained_ae_codecs(REPO, depth=depth, ratio=0.5, objective="task", device="cpu")
                out["compression_operators"][f"learned_ae_d{depth}_r05"] = _time_op(
                    lambda cs=codecs, ns=nstats: [cs[l].encode((bb_cached[l] - ns[l][0]) / ns[l][1]) for l in bb_cached], warmup=10, iters=100
                )
            out["compression_operators"]["jpeg_q85"] = _time_op(
                lambda: cv2.imencode(".jpg", lb640, [int(cv2.IMWRITE_JPEG_QUALITY), 85]), warmup=10, iters=200
            )

    # 2. EfficientDet-D0 (native 512 & controlled 640) + Faster R-CNN-MobileNetV3-FPN (nat. 800 & ctrl. 640)
    try:
        from effdet import create_model
        for ed_sz in (512, 640):
            print(f"  [Pi5 Compute] EfficientDet-D0 ({ed_sz}x{ed_sz})...")
            ed = create_model("tf_efficientdet_d0", bench_task="predict", pretrained=True, image_size=(ed_sz, ed_sz)).eval()
            lb_e, meta_e = ec.letterbox_image(img_bgr, new_shape=ed_sz, stride=128, auto=False)
            mean_ed = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std_ed = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            x_e = (ec.bgr_to_model_tensor(lb_e, device="cpu") - mean_ed) / std_ed
            def _ed_6b(m=ed, xe=x_e, me=meta_e):
                fl = list(m.model.backbone(xe))
                c = {i: ec.compress_sfp_tensor(t, tau=0.05, bits=6, per_channel=True) for i, t in enumerate(fl)}
                return ec.serialize_sfp_packet(c, me["orig_h"], me["orig_w"], me["pad_h"], me["pad_w"], bits=6, per_channel=True, codec="zstd", zstd_level=3)
            out["detectors"][f"effdet_d0_{ed_sz}"] = {
                "rss_mb": round(psutil.Process().memory_info().rss / (1024 * 1024), 1),
                "full_detector": _time_op(lambda m=ed, xe=x_e: m(xe), warmup=3, iters=min(20, iters)),
                "backbone_only": _time_op(lambda m=ed, xe=x_e: m.model.backbone(xe), warmup=3, iters=min(20, iters)),
                "edge_backbone_plus_6bpc_zstd": _time_op(_ed_6b, warmup=3, iters=min(20, iters)),
            }
            del ed
    except Exception as e:
        out["detectors"]["effdet_d0_error"] = {"error": str(e)}

    try:
        import torchvision.models.detection as tv_det
        for tag_tv, ov640 in [("mnv3_fpn_640", True), ("mnv3_fpn_800", False)]:
            print(f"  [Pi5 Compute] {tag_tv}...")
            tv = tv_det.fasterrcnn_mobilenet_v3_large_fpn(weights="DEFAULT").eval()
            if ov640:
                tv.transform.min_size = (640,); tv.transform.max_size = 640
                xtv = x640[0]
                m_tv = meta640
            else:
                xtv = torch.from_numpy(img_bgr[..., ::-1].copy().transpose(2, 0, 1)).float().div_(255.0)
                m_tv = {"orig_h": img_bgr.shape[0], "orig_w": img_bgr.shape[1], "pad_h": 0, "pad_w": 0}
            imgs_t, _ = tv.transform([xtv], None)
            def _tv_6b(m=tv, it=imgs_t, mt=m_tv):
                od = m.backbone.body(it.tensors)
                c = {i: ec.compress_sfp_tensor(od[k], tau=0.05, bits=6, per_channel=True) for i, k in enumerate(od.keys())}
                return ec.serialize_sfp_packet(c, mt["orig_h"], mt["orig_w"], mt["pad_h"], mt["pad_w"], bits=6, per_channel=True, codec="zstd", zstd_level=3)
            out["detectors"][tag_tv] = {
                "rss_mb": round(psutil.Process().memory_info().rss / (1024 * 1024), 1),
                "full_detector": _time_op(lambda m=tv, xt=xtv: m([xt]), warmup=3, iters=min(20, iters)),
                "backbone_only": _time_op(lambda m=tv, it=imgs_t: m.backbone.body(it.tensors), warmup=3, iters=min(20, iters)),
                "edge_backbone_plus_6bpc_zstd": _time_op(_tv_6b, warmup=3, iters=min(20, iters)),
            }
            del tv
    except Exception as e:
        out["detectors"]["mnv3_fpn_error"] = {"error": str(e)}

    out["temp_end_c"] = read_pi_temp_c()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / f"b4_pi5_compute_{profile}.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[saved] {p}")


def run_energy_mode(profile: str, n_frames: int = 100, trials: int = 3) -> None:
    torch.set_grad_enabled(False)
    img_bgr, img_src = ec.load_benchmark_image(REPO)
    lb640, meta640 = ec.letterbox_image(img_bgr, new_shape=640, stride=32, auto=False)
    x640 = ec.bgr_to_model_tensor(lb640, device="cpu")
    ohw, phw = (meta640["orig_h"], meta640["orig_w"]), (meta640["pad_h"], meta640["pad_w"])

    net = YOLO(str(REPO / "yolov8n.pt")).model.to("cpu").eval()
    try: net.fuse()
    except Exception: pass
    info = ec.discover_ultralytics_split(net)
    ae_d1, ae_stats = load_trained_ae_codecs(REPO, depth=1, ratio=0.5, objective="task", device="cpu")

    print(f"[Pi5 PMIC Energy] Measuring 30 s idle baseline ({profile})...")
    time.sleep(5.0)
    idle_samples = []
    t_idle = time.perf_counter()
    while time.perf_counter() - t_idle < 30.0:
        idle_samples.append(read_pi_pmic_watts())
        time.sleep(0.25)
    idle_w = float(statistics.mean(idle_samples))
    print(f"  Idle power: {idle_w:.3f} +/- {statistics.stdev(idle_samples):.3f} W")

    def _bench_energy(name: str, fn):
        reps = []
        fn()  # warmup
        for tr in range(trials):
            stop_ev = threading.Event()
            samples = []
            def _sampler():
                while not stop_ev.is_set():
                    samples.append(read_pi_pmic_watts())
                    time.sleep(0.15)
            th = threading.Thread(target=_sampler, daemon=True)
            th.start()
            t0 = time.perf_counter()
            for _ in range(n_frames):
                fn()
            dt = time.perf_counter() - t0
            stop_ev.set()
            th.join()
            pw = float(statistics.mean(samples)) if samples else idle_w
            dyn_j = max(0.0, (pw - idle_w) * dt) / float(n_frames)
            reps.append({
                "trial": tr + 1, "frames": n_frames, "duration_s": round(dt, 3),
                "mean_ms": round(dt / n_frames * 1000.0, 2),
                "mean_power_w": round(pw, 3), "dyn_j_per_frame": round(dyn_j, 4),
            })
            print(f"    {name:<18s} tr {tr+1}/{trials}: {reps[-1]['mean_ms']:6.1f} ms/f | {pw:.2f} W | dyn={dyn_j:.4f} J/f")
        dyns = [r["dyn_j_per_frame"] for r in reps]
        return {
            "trials": reps,
            "mean_ms": round(float(statistics.mean(r["mean_ms"] for r in reps)), 2),
            "mean_power_w": round(float(statistics.mean(r["mean_power_w"] for r in reps)), 3),
            "mean_dyn_j": round(float(statistics.mean(dyns)), 4),
            "sd_dyn_j": round(float(statistics.stdev(dyns)) if len(dyns) > 1 else 0.0, 4),
        }

    def _full():
        boxes, scores, cls = ec.run_ultralytics_full(net, x640, conf=0.25, iou=0.7, orig_shape=ohw, pad_hw=phw)
        return json.dumps({"dets": [[float(x) for x in b] + [float(s), int(c)] for b, s, c in zip(boxes, scores, cls)]}).encode("utf-8")
    def _sfp_dense():
        bb = ec.run_ultralytics_backbone(net, x640, info)
        c = {l: ec.compress_sfp_tensor(t, tau=0.05, bits=8, per_channel=False) for l, t in bb.items()}
        return ec.serialize_sfp_packet(c, meta640["orig_h"], meta640["orig_w"], meta640["pad_h"], meta640["pad_w"], bits=8, per_channel=False, codec="none")
    def _sfp_6b_zstd():
        bb = ec.run_ultralytics_backbone(net, x640, info)
        c = {l: ec.compress_sfp_tensor(t, tau=0.05, bits=6, per_channel=True) for l, t in bb.items()}
        return ec.serialize_sfp_packet(c, meta640["orig_h"], meta640["orig_w"], meta640["pad_h"], meta640["pad_w"], bits=6, per_channel=True, codec="zstd", zstd_level=3)
    def _sfp_4b_zstd():
        bb = ec.run_ultralytics_backbone(net, x640, info)
        c = {l: ec.compress_sfp_tensor(t, tau=0.05, bits=4, per_channel=True) for l, t in bb.items()}
        return ec.serialize_sfp_packet(c, meta640["orig_h"], meta640["orig_w"], meta640["pad_h"], meta640["pad_w"], bits=4, per_channel=True, codec="zstd", zstd_level=3)
    def _ae_edge():
        bb = ec.run_ultralytics_backbone(net, x640, info)
        zc = {l: ec.compress_sfp_tensor(ae_d1[l].encode((bb[l] - ae_stats[l][0]) / ae_stats[l][1]), tau=0.0, bits=8, per_channel=False) for l in bb}
        return ec.serialize_sfp_packet(zc, meta640["orig_h"], meta640["orig_w"], meta640["pad_h"], meta640["pad_w"], bits=8, per_channel=False, codec="zstd", zstd_level=3)
    def _jpeg():
        return cv2.imencode(".jpg", lb640, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    def _jpeg85():
        return cv2.imencode(".jpg", lb640, [int(cv2.IMWRITE_JPEG_QUALITY), 85])

    ae_pkt_sample, _ = _ae_edge()
    res = {
        "profile": profile,
        "benchmark_image": img_src,
        "geometry": "Matched 640x640 canonical square",
        "ae_trained_checkpoint": "weights/ae_v3/ae_task_d1_r05.pt",
        "ae_norm_stats": "weights/ae_v3/ae_task_d1_r05_norm_stats.pt",
        "ae_pkt_kib": round(len(ae_pkt_sample) / 1024.0, 2),
        "idle_power_w": round(idle_w, 3),
        "temp_start_c": read_pi_temp_c(),
        "full_yolov8n": _bench_energy("Full YOLOv8n+JSON", _full),
        "sfp_dense_int8": _bench_energy("SFP-Dense-INT8", _sfp_dense),
        "sfp_6bpc_zstd": _bench_energy("SFP-6bPC-zstd", _sfp_6b_zstd),
        "sfp_4bpc_zstd": _bench_energy("SFP-4bPC-zstd", _sfp_4b_zstd),
        "learned_ae_d1": _bench_energy("Learned AE (d1)", _ae_edge),
        "jpeg_q75": _bench_energy("JPEG Q75", _jpeg),
        "jpeg_q85": _bench_energy("JPEG Q85", _jpeg85),
        "temp_end_c": read_pi_temp_c(),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / f"b4_pi5_energy_{profile}.json"
    p.with_suffix(".tmp").write_text(json.dumps(res, indent=2, allow_nan=False), encoding="utf-8")
    p.with_suffix(".tmp").replace(p)
    print(f"[saved] {p}")


def run_energy_patch_mode(profile: str, n_frames: int = 100, trials: int = 3) -> None:
    """Fast Option B+ PMIC energy patch: measures trained AE (+norm_stats), direct JPEG Q85, and SFP-6bPC-zstd anchor."""
    torch.set_grad_enabled(False)
    img_bgr, img_src = ec.load_benchmark_image(REPO)
    lb640, meta640 = ec.letterbox_image(img_bgr, new_shape=640, stride=32, auto=False)
    x640 = ec.bgr_to_model_tensor(lb640, device="cpu")

    net = YOLO(str(REPO / "yolov8n.pt")).model.to("cpu").eval()
    try: net.fuse()
    except Exception: pass
    info = ec.discover_ultralytics_split(net)
    ae_d1, ae_stats = load_trained_ae_codecs(REPO, depth=1, ratio=0.5, objective="task", device="cpu")

    print(f"[Pi5 PMIC Energy Patch] Measuring 30 s idle baseline ({profile})...")
    time.sleep(5.0)
    idle_samples = []
    t_idle = time.perf_counter()
    while time.perf_counter() - t_idle < 30.0:
        idle_samples.append(read_pi_pmic_watts())
        time.sleep(0.25)
    if min(idle_samples)<=0: raise RuntimeError("PMIC invalid")
    idle_w = float(statistics.mean(idle_samples))
    print(f"  Idle power: {idle_w:.3f} +/- {statistics.stdev(idle_samples):.3f} W")

    def _bench_energy(name: str, fn):
        reps = []
        fn()
        for tr in range(trials):
            stop_ev = threading.Event()
            samples = []
            def _sampler():
                while not stop_ev.is_set():
                    samples.append(read_pi_pmic_watts())
                    time.sleep(0.15)
            th = threading.Thread(target=_sampler, daemon=True)
            th.start()
            t0 = time.perf_counter()
            count=0
            while count<n_frames or time.perf_counter()-t0<30.0:
                fn()
                count+=1
            dt = time.perf_counter() - t0
            stop_ev.set()
            th.join()
            if len(samples)<100 or min(samples)<=0 or len(samples)<dt*3:
                raise RuntimeError("Insufficient PMIC samples")
            pw=float(statistics.mean(samples))
            if pw<=idle_w: raise RuntimeError("Non-positive dynamic power")
            dyn_j = max(0.0, (pw - idle_w) * dt) / float(count)
            reps.append({
                "trial": tr + 1, "frames": count, "samples": len(samples), "duration_s": round(dt, 3),
                "mean_ms": round(dt / count * 1000.0, 2),
                "mean_power_w": round(pw, 3), "dyn_j_per_frame": round(dyn_j, 4),
            })
            print(f"    {name:<20s} tr {tr+1}/{trials}: {reps[-1]['mean_ms']:6.1f} ms/f | {pw:.2f} W | dyn={dyn_j:.4f} J/f")
        dyns = [r["dyn_j_per_frame"] for r in reps]
        return {
            "trials": reps,
            "mean_ms": round(float(statistics.mean(r["mean_ms"] for r in reps)), 2),
            "mean_power_w": round(float(statistics.mean(r["mean_power_w"] for r in reps)), 3),
            "mean_dyn_j": round(float(statistics.mean(dyns)), 4),
            "sd_dyn_j": round(float(statistics.stdev(dyns)) if len(dyns) > 1 else 0.0, 4),
        }

    def _sfp_6b_zstd():
        bb = ec.run_ultralytics_backbone(net, x640, info)
        c = {l: ec.compress_sfp_tensor(t, tau=0.05, bits=6, per_channel=True) for l, t in bb.items()}
        return ec.serialize_sfp_packet(c, meta640["orig_h"], meta640["orig_w"], meta640["pad_h"], meta640["pad_w"], bits=6, per_channel=True, codec="zstd", zstd_level=3)

    def _ae_edge_trained():
        bb = ec.run_ultralytics_backbone(net, x640, info)
        zc = {l: ec.compress_sfp_tensor(ae_d1[l].encode((bb[l] - ae_stats[l][0]) / ae_stats[l][1]), tau=0.0, bits=8, per_channel=False) for l in bb}
        return ec.serialize_sfp_packet(zc, meta640["orig_h"], meta640["orig_w"], meta640["pad_h"], meta640["pad_w"], bits=8, per_channel=False, codec="zstd", zstd_level=3)

    def _jpeg85():
        return cv2.imencode(".jpg", lb640, [int(cv2.IMWRITE_JPEG_QUALITY), 85])

    ae_pkt, _ = _ae_edge_trained()
    res = {
        "profile": profile,
        "benchmark_image": img_src,
        "geometry": "Matched 640x640 canonical square",
        "ae_trained_checkpoint": "weights/ae_v3/ae_task_d1_r05.pt",
        "ae_norm_stats": "weights/ae_v3/ae_task_d1_r05_norm_stats.pt",
        "ae_pkt_kib": round(len(ae_pkt) / 1024.0, 2),
        "idle_power_w": round(idle_w, 3),
        "temp_start_c": read_pi_temp_c(),
        "sfp_6bpc_zstd_anchor": _bench_energy("SFP-6bPC-zstd (anc)", _sfp_6b_zstd),
        "learned_ae_d1_trained": _bench_energy("Learned AE (trained)", _ae_edge_trained),
        "jpeg_q85": _bench_energy("JPEG Q85", _jpeg85),
        "temp_end_c": read_pi_temp_c(),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / f"b4_pi5_energy_patch_{profile}.json"
    p.with_suffix(".tmp").write_text(json.dumps(res, indent=2, allow_nan=False), encoding="utf-8")
    p.with_suffix(".tmp").replace(p)
    print(f"[saved] {p}")


def run_hil_client(server_ip: str, port: int, tag: str, use_tls: bool, n_reps: int = 30) -> None:
    """Live Pi 5 -> Ubuntu Server TCP / TLS 1.3 transfer + E2E timing benchmark."""
    torch.set_grad_enabled(False)
    img_bgr, _ = ec.load_benchmark_image(REPO)
    lb640, meta640 = ec.letterbox_image(img_bgr, new_shape=640, stride=32, auto=False)
    _, jbuf = cv2.imencode(".jpg", lb640, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    jpeg_bytes = jbuf.tobytes()

    net = YOLO(str(REPO / "yolov8n.pt")).model.to("cpu").eval()
    try: net.fuse()
    except Exception: pass
    info = ec.discover_ultralytics_split(net)
    x640 = ec.bgr_to_model_tensor(lb640, device="cpu")
    bb = ec.run_ultralytics_backbone(net, x640, info)
    c8 = {l: ec.compress_sfp_tensor(t, tau=0.05, bits=8, per_channel=False) for l, t in bb.items()}
    p_dense, _ = ec.serialize_sfp_packet(c8, meta640["orig_h"], meta640["orig_w"], meta640["pad_h"], meta640["pad_w"], bits=8, per_channel=False, codec="none")
    c6 = {l: ec.compress_sfp_tensor(t, tau=0.05, bits=6, per_channel=True) for l, t in bb.items()}
    p_6b, _ = ec.serialize_sfp_packet(c6, meta640["orig_h"], meta640["orig_w"], meta640["pad_h"], meta640["pad_w"], bits=6, per_channel=True, codec="zstd", zstd_level=3)
    p_json = json.dumps({"dets": [[10, 10, 50, 50, 0.9, 0]] * 5}).encode("utf-8")

    raw_sock = socket.create_connection((server_ip, port), timeout=30)
    if use_tls:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        ctx.minimum_version = ssl.TLSVersion.TLSv1_3
        t_hs0 = time.perf_counter()
        conn = ctx.wrap_socket(raw_sock, server_hostname=server_ip)
        tls_hs_ms = (time.perf_counter() - t_hs0) * 1000.0
    else:
        conn = raw_sock
        tls_hs_ms = 0.0

    def _recv_exact(n):
        buf = bytearray()
        while len(buf) < n:
            ch = conn.recv(n - len(buf))
            if not ch: raise ConnectionError("EOF")
            buf.extend(ch)
        return bytes(buf)

    paths = [
        ("full_edge_json", 3, p_json),
        ("jpeg_q75", 2, jpeg_bytes),
        ("sfp_6bpc_zstd", 1, p_6b),
        ("sfp_dense_int8", 1, p_dense),
    ]
    res = {"tag": tag, "tls13": use_tls, "tls_handshake_ms": round(tls_hs_ms, 2), "paths": {}}
    try:
        for name, mtype, body in paths:
            rtts, srv_ms_list = [], []
            hdr = struct.pack("<II", mtype, len(body))
            for _ in range(n_reps):
                t0 = time.perf_counter()
                conn.sendall(hdr + body)
                ack = _recv_exact(8)
                tot_ms = (time.perf_counter() - t0) * 1000.0
                _, sm = struct.unpack("<If", ack)
                rtts.append(tot_ms)
                srv_ms_list.append(sm)
            res["paths"][name] = {
                "bytes": len(body),
                "kib": round(len(body) / 1024.0, 2),
                "tx_plus_srv_mean_ms": round(float(np.mean(rtts)), 2),
                "tx_plus_srv_p95_ms": round(float(np.percentile(rtts, 95)), 2),
                "srv_mean_ms": round(float(np.mean(srv_ms_list)), 2),
                "net_tx_mean_ms": round(float(np.mean(rtts) - np.mean(srv_ms_list)), 2),
            }
            print(f"  [{tag} tls={use_tls}] {name:<16s} ({len(body)/1024:6.1f} KiB): net={res['paths'][name]['net_tx_mean_ms']:7.1f} ms | srv={res['paths'][name]['srv_mean_ms']:5.1f} ms | tot_p95={res['paths'][name]['tx_plus_srv_p95_ms']:7.1f} ms")
    finally:
        conn.close()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / f"b4_pi5_hil_{tag}{'_tls13' if use_tls else ''}.json"
    p.with_suffix(".tmp").write_text(json.dumps(res, indent=2, allow_nan=False), encoding="utf-8")
    p.with_suffix(".tmp").replace(p)
    print(f"[saved] {p}")


def run_tls_compare_client(
    server_ip: str,
    plain_port: int,
    tls_port: int,
    sessions: int = 3,
    n_reps: int = 30,
) -> None:
    """
    Option B+ Matched Unshaped LAN Plain-TCP vs. TLS 1.3 Comparison:
    Runs alternating sessions (plain -> tls -> plain -> tls -> ...) with identical packets
    to measure true incremental end-to-end TLS 1.3 overhead (mean +/- SD) without conflating
    socket reads with isolated AES decryption.
    """
    torch.set_grad_enabled(False)
    img_bgr, _ = ec.load_benchmark_image(REPO)
    lb640, meta640 = ec.letterbox_image(img_bgr, new_shape=640, stride=32, auto=False)
    _, jbuf75 = cv2.imencode(".jpg", lb640, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    _, jbuf85 = cv2.imencode(".jpg", lb640, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    jpeg75_bytes = jbuf75.tobytes()
    jpeg85_bytes = jbuf85.tobytes()

    net = YOLO(str(REPO / "yolov8n.pt")).model.to("cpu").eval()
    try: net.fuse()
    except Exception: pass
    info = ec.discover_ultralytics_split(net)
    x640 = ec.bgr_to_model_tensor(lb640, device="cpu")
    bb = ec.run_ultralytics_backbone(net, x640, info)
    c8 = {l: ec.compress_sfp_tensor(t, tau=0.05, bits=8, per_channel=False) for l, t in bb.items()}
    p_dense, _ = ec.serialize_sfp_packet(c8, meta640["orig_h"], meta640["orig_w"], meta640["pad_h"], meta640["pad_w"], bits=8, per_channel=False, codec="none")
    c6 = {l: ec.compress_sfp_tensor(t, tau=0.05, bits=6, per_channel=True) for l, t in bb.items()}
    p_6b, _ = ec.serialize_sfp_packet(c6, meta640["orig_h"], meta640["orig_w"], meta640["pad_h"], meta640["pad_w"], bits=6, per_channel=True, codec="zstd", zstd_level=3)
    p_json = json.dumps({"dets": [[10, 10, 50, 50, 0.9, 0]] * 5}).encode("utf-8")

    paths = [
        ("full_edge_json", 3, p_json),
        ("jpeg_q75", 2, jpeg75_bytes),
        ("jpeg_q85", 2, jpeg85_bytes),
        ("sfp_6bpc_zstd", 1, p_6b),
        ("sfp_dense_int8", 1, p_dense),
    ]

    def _run_one_session(use_tls: bool) -> dict[str, Any]:
        port = tls_port if use_tls else plain_port
        raw_sock = socket.create_connection((server_ip, port), timeout=30)
        raw_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if use_tls:
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
            ctx.minimum_version = ssl.TLSVersion.TLSv1_3
            t_hs0 = time.perf_counter()
            conn = ctx.wrap_socket(raw_sock, server_hostname=server_ip)
            tls_hs_ms = (time.perf_counter() - t_hs0) * 1000.0
        else:
            conn = raw_sock
            tls_hs_ms = 0.0

        def _recv_exact(n):
            buf = bytearray()
            while len(buf) < n:
                ch = conn.recv(n - len(buf))
                if not ch: raise ConnectionError("EOF")
                buf.extend(ch)
            return bytes(buf)

        out_s: dict[str, Any] = {"tls13": use_tls, "tls_handshake_ms": round(tls_hs_ms, 2), "paths": {}}
        try:
            for name, mtype, body in paths:
                hdr = struct.pack("<II", mtype, len(body))
                # 2 warmup packets per path
                for _ in range(2):
                    conn.sendall(hdr + body)
                    _recv_exact(8)
                rtts, srv_ms_list = [], []
                for _ in range(n_reps):
                    t0 = time.perf_counter()
                    conn.sendall(hdr + body)
                    ack = _recv_exact(8)
                    tot_ms = (time.perf_counter() - t0) * 1000.0
                    _, sm = struct.unpack("<If", ack)
                    rtts.append(tot_ms)
                    srv_ms_list.append(sm)
                out_s["paths"][name] = {
                    "bytes": len(body),
                    "kib": round(len(body) / 1024.0, 2),
                    "samples_ms":rtts,
                    "e2e_mean_ms": round(float(np.mean(rtts)), 2),
                    "e2e_sd_ms": round(float(np.std(rtts, ddof=1)), 2),
                    "e2e_p95_ms": round(float(np.percentile(rtts, 95)), 2),
                    "srv_post_read_mean_ms": round(float(np.mean(srv_ms_list)), 2),
                }
        finally:
            conn.close()
        return out_s

    paired_sessions = []
    for s_idx in range(sessions):
        print(f"\n[TLS Compare] Alternating Session {s_idx+1}/{sessions}: matched TCP/TLS...")
        order=[True,False] if s_idx%2 else [False,True]
        pair={tls:_run_one_session(use_tls=tls) for tls in order}
        plain_res,tls_res=pair[False],pair[True]
        paired_sessions.append({"session": s_idx + 1, "tls_first":order[0], "plain": plain_res, "tls13": tls_res})
        for name, _, _ in paths:
            pm = plain_res["paths"][name]["e2e_mean_ms"]
            tm = tls_res["paths"][name]["e2e_mean_ms"]
            print(f"    {name:<16s}: plain={pm:6.2f} ms | tls13={tm:6.2f} ms | delta={tm - pm:+6.2f} ms (HS={tls_res['tls_handshake_ms']:.2f} ms)")

    hs_vals = [ps["tls13"]["tls_handshake_ms"] for ps in paired_sessions]
    summary: dict[str, Any] = {
        "tls_handshake_mean_ms": round(float(statistics.mean(hs_vals)), 2),
        "tls_handshake_sd_ms": round(float(statistics.stdev(hs_vals)) if len(hs_vals) > 1 else 0.0, 2),
        "paths": {},
    }
    for name, _, body in paths:
        p_means = [ps["plain"]["paths"][name]["e2e_mean_ms"] for ps in paired_sessions]
        t_means = [ps["tls13"]["paths"][name]["e2e_mean_ms"] for ps in paired_sessions]
        p_p95s = [ps["plain"]["paths"][name]["e2e_p95_ms"] for ps in paired_sessions]
        t_p95s = [ps["tls13"]["paths"][name]["e2e_p95_ms"] for ps in paired_sessions]
        deltas = [t - p for t, p in zip(t_means, p_means)]
        srv_p = [ps["plain"]["paths"][name]["srv_post_read_mean_ms"] for ps in paired_sessions]
        srv_t = [ps["tls13"]["paths"][name]["srv_post_read_mean_ms"] for ps in paired_sessions]
        summary["paths"][name] = {
            "kib": round(len(body) / 1024.0, 2),
            "plain_e2e_mean_ms": round(float(statistics.mean(p_means)), 2),
            "plain_e2e_sd_ms": round(float(statistics.stdev(p_means)) if len(p_means) > 1 else 0.0, 2),
            "plain_e2e_p95_ms": round(float(statistics.mean(p_p95s)), 2),
            "tls13_e2e_mean_ms": round(float(statistics.mean(t_means)), 2),
            "tls13_e2e_sd_ms": round(float(statistics.stdev(t_means)) if len(t_means) > 1 else 0.0, 2),
            "tls13_e2e_p95_ms": round(float(statistics.mean(t_p95s)), 2),
            "incremental_tls_delta_mean_ms": round(float(statistics.mean(deltas)), 2),
            "incremental_tls_delta_sd_ms": round(float(statistics.stdev(deltas)) if len(deltas) > 1 else 0.0, 2),
            "plain_srv_post_read_ms": round(float(statistics.mean(srv_p)), 2),
            "tls13_srv_post_read_ms": round(float(statistics.mean(srv_t)), 2),
        }

    res = {
        "protocol": "Alternating matched unshaped LAN sessions (Plain TCP vs TLS 1.3)",
        "sessions": sessions,
        "reps_per_session": n_reps,
        "summary": summary,
        "paired_sessions": paired_sessions,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / "b4_pi5_hil_tls_compare.json"
    p.with_suffix(".tmp").write_text(json.dumps(res, indent=2, allow_nan=False), encoding="utf-8")
    p.with_suffix(".tmp").replace(p)
    print(f"\n[saved] {p}")


def run_blackout_subtest(
    server_ip: str,
    port: int,
    tag: str,
    blackout_s: float = 3.0,
    total_s: float = 48.0,
    iface: str = "wlan0",
) -> None:
    """
    Rule 7 / R4.8 Intermittent Connectivity Sub-Test:
    Compares latest-frame-drop (LIFO fresh-frame queue, maxsize=1) vs deep FIFO TCP bufferbloat
    across a 3.0 s link blackout.
      - tag == 'netem_blackout': GENUINE kernel-level tc/netem loss 100% on <iface> (with
        guaranteed try/finally restoration), capturing real TCP RTO backoff & socket stall!
      - tag == 'synthetic_blackout': application-level sender pause (legacy fallback).
    """
    use_netem = (tag == "netem_blackout")
    if use_netem:
        # Fail fast if passwordless/cached sudo tc is not ready!
        chk = subprocess.run(["sudo", "-n", "tc", "qdisc", "show", "dev", iface], capture_output=True, text=True)
        if chk.returncode != 0:
            raise RuntimeError(
                f"Kernel netem blackout requires cached sudo for tc on {iface}. "
                f"Run 'sudo -v' first, then re-run this command. stderr={chk.stderr.strip()}"
            )
        if any(" root " in line and not re.match(r"qdisc (mq|fq_codel|pfifo_fast|noqueue) 0:",line) for line in chk.stdout.splitlines()):
            raise RuntimeError("Custom root qdisc present. Preserve it and use a clean test interface.")

    torch.set_grad_enabled(False)
    img_bgr, _ = ec.load_benchmark_image(REPO)
    lb640, meta640 = ec.letterbox_image(img_bgr, new_shape=640, stride=32, auto=False)
    net = YOLO(str(REPO / "yolov8n.pt")).model.to("cpu").eval()
    try: net.fuse()
    except Exception: pass
    info = ec.discover_ultralytics_split(net)
    bb = ec.run_ultralytics_backbone(net, ec.bgr_to_model_tensor(lb640), info)
    c6 = {l: ec.compress_sfp_tensor(t, tau=0.05, bits=6, per_channel=True) for l, t in bb.items()}
    pkt, _ = ec.serialize_sfp_packet(c6, meta640["orig_h"], meta640["orig_w"], meta640["pad_h"], meta640["pad_w"], bits=6, per_channel=True, codec="zstd", zstd_level=3)
    hdr_pkt = struct.pack("<II", 1, len(pkt)) + pkt

    def _run_policy(policy: str) -> dict[str, Any]:
        import collections
        q_buf = collections.deque(maxlen=1 if policy == "lifo_fresh" else 128)
        stop_ev = threading.Event()
        ages_ms = []
        tx_stalls_ms = []
        dropped = [0]
        sent = [0]
        netem_log: dict[str, Any] = {}

        def _producer():
            fid = 0
            t_end = time.perf_counter() + total_s
            while time.perf_counter() < t_end and not stop_ev.is_set():
                if policy == "lifo_fresh" and len(q_buf) == 1:
                    dropped[0] += 1
                q_buf.append((fid, time.perf_counter()))
                fid += 1
                time.sleep(0.25)  # 4 FPS surveillance capture

        def _kernel_netem_blackout():
            import sys
            if stop_ev.wait(8): return
            try:
                for offset in [8,26]:
                    if stop_ev.wait(max(0,offset-(time.perf_counter()-origin))): return
                    result=subprocess.run(["sudo","-n","bash",str(REPO/"outage.sh"),iface,str(blackout_s)],
                                    capture_output=True,text=True,timeout=15)
                    if result.returncode: raise RuntimeError(result.stderr)
                    duration,loss=result.stdout.strip().split()
                    netem_log.setdefault("events",[]).append(dict(offset_s=offset,actual_s=float(duration),dropped=int(loss)))
                    print("Verified outage",policy,netem_log["events"][-1])
            except Exception as exc:
                netem_log["failure"]=str(exc)
                print("OUTAGE FAILED",exc,file=sys.stderr)
        conn = socket.create_connection((server_ip, port), timeout=25)
        origin=time.perf_counter()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.settimeout(25)
        prod = threading.Thread(target=_producer, daemon=True)
        prod.start()
        netem_th = None
        if use_netem:
            netem_th = threading.Thread(target=_kernel_netem_blackout, daemon=True)
            netem_th.start()

        t_start = time.perf_counter()
        blackout_done = False
        try:
            while time.perf_counter() - t_start < total_s:
                if (not use_netem) and (not blackout_done) and (time.perf_counter() - t_start) >= 8.0:
                    time.sleep(blackout_s)
                    blackout_done = True
                if not q_buf:
                    time.sleep(0.01)
                    continue
                fid, cap_t = q_buf.pop() if policy == "lifo_fresh" else q_buf.popleft()
                t_tx0 = time.perf_counter()
                conn.sendall(hdr_pkt)
                buf = bytearray()
                while len(buf) < 8:
                    ch = conn.recv(8 - len(buf))
                    if not ch: raise ConnectionError("EOF")
                    buf.extend(ch)
                t_now = time.perf_counter()
                tx_stalls_ms.append((t_now - t_tx0) * 1000.0)
                ages_ms.append((t_now - cap_t) * 1000.0)
                sent[0] += 1
        finally:
            stop_ev.set()
            if netem_th is not None:
                netem_th.join(timeout=blackout_s + 5.0)

            prod.join(timeout=2)
            conn.close()

        if use_netem:
            events=netem_log.get("events",[])
            if len(events)!=2 or any(abs(e["actual_s"]-blackout_s)>.3 or e["dropped"]<1 for e in events) or sum(t>2000 for t in tx_stalls_ms)<2:
                raise RuntimeError("Unconfirmed outages: "+str(netem_log))
            netem_log["drop_actual_s"]=statistics.mean(e["actual_s"] for e in events)
        return {
            "events":netem_log.get("events",[]),
            "age_samples_ms":ages_ms, "tx_samples_ms":tx_stalls_ms,
            "policy": policy,
            "mechanism": f"kernel_tc_netem_loss_100pct ({iface})" if use_netem else "application_sender_pause",
            "kernel_drop_actual_s": netem_log.get("drop_actual_s"),
            "frames_pending_at_end":len(q_buf),
            "frames_delivered": sent[0],
            "frames_dropped_stale": dropped[0],
            "max_single_tx_stall_ms": round(float(np.max(tx_stalls_ms)) if tx_stalls_ms else 0.0, 1),
            "age_mean_ms": round(float(np.mean(ages_ms)) if ages_ms else 0.0, 1),
            "age_p95_ms": round(float(np.percentile(ages_ms, 95)) if ages_ms else 0.0, 1),
            "age_max_ms": round(float(np.max(ages_ms)) if ages_ms else 0.0, 1),
            "post_blackout_last10_mean_ms": round(float(np.mean(ages_ms[-10:])) if len(ages_ms) >= 10 else 0.0, 1),
        }

    try:
        res = {
            "tag": tag,
            "mechanism": f"kernel_tc_netem_loss_100pct ({iface})" if use_netem else "application_sender_pause",
            "iface": iface if use_netem else None,
            "blackout_s": blackout_s,
            "total_s": total_s,
            "fifo_bufferbloat": _run_policy("fifo_bufferbloat"),
            "lifo_fresh": _run_policy("lifo_fresh"),
        }
    finally:
        if use_netem and "netem 7b1:" in subprocess.check_output(["tc","qdisc","show","dev",iface],text=True):
            raise RuntimeError("Remove remaining test qdisc immediately")

    print("  [Blackout]", json.dumps(res, indent=2))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / f"b4_pi5_blackout_{tag}.json"
    p.with_suffix(".tmp").write_text(json.dumps(res, indent=2, allow_nan=False), encoding="utf-8")
    p.with_suffix(".tmp").replace(p)
    print(f"[saved] {p}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["compute", "energy", "energy-patch", "hil", "tls-compare", "blackout"], required=True)
    ap.add_argument("--profile", default="stock")
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--server", default="192.168.1.100")
    ap.add_argument("--port", type=int, default=65432)
    ap.add_argument("--plain-port", type=int, default=65432)
    ap.add_argument("--tls-port", type=int, default=65433)
    ap.add_argument("--sessions", type=int, default=3)
    ap.add_argument("--tag", default="bw_test")
    ap.add_argument("--iface", default="wlan0")
    ap.add_argument("--tls", action="store_true")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--blackout-s", type=float, default=3.0)
    args = ap.parse_args()

    if args.mode == "compute":
        run_compute_mode(args.profile, args.iters)
    elif args.mode == "energy":
        run_energy_mode(args.profile, n_frames=args.frames)
    elif args.mode == "energy-patch":
        run_energy_patch_mode(args.profile, n_frames=args.frames)
    elif args.mode == "hil":
        run_hil_client(args.server, args.port, args.tag, args.tls, n_reps=args.reps)
    elif args.mode == "tls-compare":
        run_tls_compare_client(args.server, args.plain_port, args.tls_port, sessions=args.sessions, n_reps=args.reps)
    elif args.mode == "blackout":
        run_blackout_subtest(args.server, args.port, args.tag, blackout_s=args.blackout_s, iface=args.iface)


if __name__ == "__main__":
    main()
