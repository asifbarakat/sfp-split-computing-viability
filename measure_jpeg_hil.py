#!/usr/bin/env python3
"""Measure JPEG vs SFP transmission time over a tc/netem-shaped link.
Run --server on the cloud host and --client on the edge."""

from __future__ import annotations

import argparse
import math
import os
import socket
import struct
import time

PORT = 65432
PAYLOADS_KB = [163, 309, 700]      # full-quality JPEG, ~500KB-target JPEG, SFP reference
LABELS = {163: "JPEG full-quality (163 KB)", 309: "JPEG ~500KB target (309 KB)",
          700: "SFP INT8 (700 KB, cross-check)"}


def recv_exact(conn, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(min(65536, n - len(buf)))
        if not chunk:
            raise ConnectionError("peer closed mid-payload")
        buf += chunk
    return buf


def run_server():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("0.0.0.0", PORT))
        s.listen(8)
        print(f"[SERVER] listening on :{PORT} (Ctrl-C to stop)")
        while True:
            conn, addr = s.accept()
            with conn:
                try:
                    n = struct.unpack(">I", recv_exact(conn, 4))[0]
                    recv_exact(conn, n)
                    conn.sendall(b"\x01")        # ACK: full payload received
                except (ConnectionError, struct.error):
                    pass


def ci95(xs):
    n = len(xs)
    m = sum(xs) / n
    sd = (sum((x - m) ** 2 for x in xs) / (n - 1)) ** 0.5 if n > 1 else 0.0
    h = 1.96 * sd / math.sqrt(n) if n > 1 else 0.0
    return m, sd, m - h, m + h


def run_client(host, reps):
    from output_logger import ResultLogger
    log = ResultLogger("measure_jpeg_hil")
    log.log(f"client -> {host}:{PORT}  reps={reps}  (time = connect+send+ACK per payload)")
    results = {}
    for kb in PAYLOADS_KB:
        data = os.urandom(kb * 1024)             # content irrelevant to TCP wire time
        header = struct.pack(">I", len(data))
        times_ms = []
        for r in range(reps):
            t0 = time.perf_counter()
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.connect((host, PORT))
                s.sendall(header + data)
                ack = s.recv(1)                  # blocks until server has the full payload
            if ack != b"\x01":
                raise RuntimeError("missing ACK")
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            if (r + 1) % 10 == 0:
                log.log(f"  {LABELS[kb]}: {r+1}/{reps}  last={times_ms[-1]:.0f} ms")
        m, sd, lo, hi = ci95(times_ms)
        results[str(kb)] = {"label": LABELS[kb], "payload_kb": kb, "mean_ms": round(m, 1),
                            "std_ms": round(sd, 1), "ci95_ms": [round(lo, 1), round(hi, 1)]}
        log.log(f"[{LABELS[kb]}] mean={m:.1f} ms (95% CI [{lo:.1f}, {hi:.1f}]), std={sd:.1f}")
    log.save_json({"reps": reps, "host": host, "transmission_ms": results,
                   "note": "Replaces the per-byte extrapolation in tab:jpegtx with measured "
                           "HIL transmission over the tc/netem 1Mbps/150ms/2%-loss link."})
    log.finalize()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--server", action="store_true")
    ap.add_argument("--client", action="store_true")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--reps", type=int, default=100)
    args = ap.parse_args()
    if args.server:
        run_server()
    elif args.client:
        run_client(args.host, args.reps)
    else:
        ap.error("choose --server or --client")


if __name__ == "__main__":
    main()
