#!/usr/bin/env python3
"""Measure zstd encode latency on the real SFP payload (sfp_payload_sample.bin), avoiding
zstd's incompressible-data fast path."""

import os
import sys
import time
import statistics
import zstandard
from output_logger import ResultLogger

PAYLOAD_FILE = "sfp_payload_sample.bin"
LEVEL = 3          # fast, deployable level (matches the paper's reported level)
WARMUP = 20
REPS = 100


def main():
    log = ResultLogger("measure_zstd_latency")

    if not os.path.exists(PAYLOAD_FILE):
        log.log(f"ERROR: '{PAYLOAD_FILE}' not found in the current directory.")
        print(f"Make sure you transferred '{PAYLOAD_FILE}' to the Pi (git pull, or scp it).")
        sys.exit(1)

    with open(PAYLOAD_FILE, "rb") as f:
        data = f.read()

    cctx = zstandard.ZstdCompressor(level=LEVEL)
    compressed = cctx.compress(data)
    log.log(f"Loaded {len(data)} bytes ({len(data)/1024:.0f} KB) from {PAYLOAD_FILE}")
    log.log(f"zstd level {LEVEL}: {len(data)/1024:.0f} KB -> {len(compressed)/1024:.0f} KB "
            f"({100*(1-len(compressed)/len(data)):.1f}% reduction)")

    # Warmup to saturate caches / branch predictors.
    for _ in range(WARMUP):
        cctx.compress(data)

    # Per-iteration timing (so we get a std, not just a mean).
    log.log(f"Running {REPS} compression iterations...")
    times_ms = []
    for _ in range(REPS):
        t = time.perf_counter()
        cctx.compress(data)
        times_ms.append((time.perf_counter() - t) * 1000.0)

    mean_ms = statistics.mean(times_ms)
    std_ms = statistics.pstdev(times_ms)
    log.log(f"zstd (level {LEVEL}) encode latency: {mean_ms:.2f} +/- {std_ms:.2f} ms "
            f"(min {min(times_ms):.2f}, max {max(times_ms):.2f})")

    results = {
        "payload_file": PAYLOAD_FILE,
        "payload_bytes": len(data),
        "payload_kb": round(len(data) / 1024, 1),
        "compressed_kb": round(len(compressed) / 1024, 1),
        "reduction_pct": round(100 * (1 - len(compressed) / len(data)), 1),
        "zstd_level": LEVEL,
        "reps": REPS,
        "mean_encode_ms": round(mean_ms, 2),
        "std_encode_ms": round(std_ms, 2),
        "min_encode_ms": round(min(times_ms), 2),
        "max_encode_ms": round(max(times_ms), 2),
        "note": "Measured on real SFP payload to avoid zstd's incompressible fast-path.",
    }
    log.save_json({"zstd_latency": results})
    log.finalize()


if __name__ == "__main__":
    main()
