#!/usr/bin/env python3
"""Server fan-out: benchmark the full detector against an isolated neck+head (layers 10-22)
on CPU, single-stream and under concurrent load."""
from __future__ import annotations
import os, time, platform
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from ultralytics import YOLO
from output_logger import ResultLogger

ITERS, WARMUP = 200, 20
BACKBONE_LAST = 9


def run_backbone(net, x):
    """Run layers 0..9, returning the saved-output list y (indexed by layer)."""
    y = []
    for m in net.model:
        if m.i > BACKBONE_LAST:
            break
        if m.f != -1:
            x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
        x = m(x)
        y.append(x if m.i in net.save else None)
    return y


def run_neckhead(net, y_bb):
    """Replay ONLY layers 10..22 from cached backbone outputs (real isolated neck+head)."""
    y = list(y_bb)
    x = y[BACKBONE_LAST]
    for m in net.model:
        if m.i <= BACKBONE_LAST:
            continue
        if m.f != -1:
            x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
        x = m(x)
        y.append(x if m.i in net.save else None)
    return x


def bench_single(fn, iters=ITERS):
    with torch.no_grad():
        for _ in range(WARMUP):
            fn()
        lat = []
        for _ in range(iters):
            t = time.perf_counter(); fn(); lat.append((time.perf_counter() - t) * 1000)
    return float(np.mean(lat)), float(np.std(lat))


def bench_concurrent(fn, workers, n_tasks):
    with torch.no_grad():
        for _ in range(WARMUP):
            fn()
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(lambda _: fn(), range(n_tasks)))
        wall = time.perf_counter() - t0
    return n_tasks / wall                      # aggregate frames/s


def main():
    torch.set_grad_enabled(False)
    torch.set_num_threads(1)                    # 1 intra-op thread; concurrency comes from workers
    log = ResultLogger("measure_fanout")
    W = os.cpu_count() or 4
    log.log(f"CPU={platform.processor()} cores={W} (torch intra-op threads=1)")
    net = YOLO("yolov8n.pt").model.to("cpu").eval()
    x = torch.rand(1, 3, 640, 640)
    y_bb = run_backbone(net, x)                 # cache backbone outputs for the neck+head op

    full = lambda: net(x)
    neckhead = lambda: run_neckhead(net, y_bb)

    t_full, s_full = bench_single(full)
    t_nh, s_nh = bench_single(neckhead)
    log.log(f"[single] full={t_full:.2f}+/-{s_full:.2f} ms  neck+head={t_nh:.2f}+/-{s_nh:.2f} ms  "
            f"fan-out={t_full/t_nh:.2f}x")

    M = 4 * W
    thr_full = bench_concurrent(full, W, M)
    thr_nh = bench_concurrent(neckhead, W, M)
    log.log(f"[concurrent W={W}] codec(full)={thr_full:.1f} fps  SFP(neck+head)={thr_nh:.1f} fps  "
            f"fan-out={thr_nh/thr_full:.2f}x")

    res = {"cpu": platform.processor(), "cores": W,
           "single_full_ms": round(t_full, 2), "single_neckhead_ms": round(t_nh, 2),
           "single_fanout": round(t_full / t_nh, 2),
           "concurrent_full_fps": round(thr_full, 1), "concurrent_neckhead_fps": round(thr_nh, 1),
           "measured_fanout": round(thr_nh / thr_full, 2),
           "streams_per_server_at_1fps": {"codec": round(thr_full, 1), "sfp": round(thr_nh, 1)}}
    for k, v in res.items():
        log.log(f"{k}: {v}")
    log.save_json(res); log.finalize()


if __name__ == "__main__":
    main()
