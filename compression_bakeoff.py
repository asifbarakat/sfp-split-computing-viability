"""Lossless codec bake-off on the deployed dense INT8 SFP payload: compares general-purpose
and structure-aware coders on payload size and encode time. Lossless coders round-trip
bit-identically, so detection mAP/fidelity are unchanged; only size and speed differ."""

from __future__ import annotations
import argparse
import bz2
import lzma
import random
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
import torch
import zstandard as zstd
from output_logger import ResultLogger
from matching_robustness_experiments import (extract_sfp, quantize_uint8, threshold_abs,
                                             LAYERS, TAU, VAL_DIR)

try:
    import lz4.frame as lz4f
except Exception:
    lz4f = None
try:
    import brotli
except Exception:
    brotli = None

_z3, _z19, _z22 = (zstd.ZstdCompressor(level=l) for l in (3, 19, 22))

# Each coder: name -> (compress(bytes)->bytes, decompress(bytes)->bytes). PNG handled separately.
CODERS = {
    "zstd-3":  (_z3.compress, zstd.ZstdDecompressor().decompress),
    "zstd-19": (_z19.compress, zstd.ZstdDecompressor().decompress),
    "zstd-22": (_z22.compress, zstd.ZstdDecompressor().decompress),
    "zlib-9":  (lambda b: zlib.compress(b, 9), zlib.decompress),
    "lzma":    (lzma.compress, lzma.decompress),
    "bz2-9":   (lambda b: bz2.compress(b, 9), bz2.decompress),
}
if lz4f is not None:
    CODERS["lz4"] = (lz4f.compress, lz4f.decompress)
if brotli is not None:
    CODERS["brotli-11"] = (lambda b: brotli.compress(b, quality=11), brotli.decompress)


def png_tiles(qs):
    """PNG-encode each layer's uint8 codes as a 2D (C*H, W) image; return (total_bytes, ok)."""
    total, ok = 0, True
    for q in qs:
        c, h, w = q.shape[1], q.shape[2], q.shape[3]
        arr = q.reshape(c * h, w).cpu().numpy().astype(np.uint8)
        enc = cv2.imencode(".png", arr, [cv2.IMWRITE_PNG_COMPRESSION, 9])[1]
        total += len(enc)
        dec = cv2.imdecode(enc, cv2.IMREAD_UNCHANGED)
        ok = ok and np.array_equal(dec, arr)
    return total, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=200)
    args = ap.parse_args()
    random.seed(42); torch.manual_seed(42)
    from ultralytics import YOLO
    imgs = sorted(str(p) for p in VAL_DIR.glob("*.jpg"))
    imgs = random.Random(42).sample(imgs, min(args.limit, len(imgs)))
    log = ResultLogger("compression_bakeoff")
    log.log(f"n={len(imgs)} tau={TAU} coders={list(CODERS)+['png-tiled']}")
    model = YOLO("yolov8n.pt")

    size = {k: [] for k in list(CODERS) + ["png-tiled", "dense"]}
    ms = {k: [] for k in list(CODERS) + ["png-tiled"]}
    lossless = {k: True for k in list(CODERS) + ["png-tiled"]}

    for k, img in enumerate(imgs):
        raw, _ = extract_sfp(model, img)
        qs = [quantize_uint8(threshold_abs(raw[l], TAU))[1] for l in LAYERS]
        buf = b"".join(q.cpu().numpy().tobytes() for q in qs)
        size["dense"].append(len(buf) / 1024)
        for name, (comp, decomp) in CODERS.items():
            t = time.perf_counter(); c = comp(buf); ms[name].append((time.perf_counter() - t) * 1000)
            size[name].append(len(c) / 1024)
            if k == 0:
                lossless[name] = (decomp(c) == buf)
        t = time.perf_counter(); png_bytes, png_ok = png_tiles(qs); ms["png-tiled"].append((time.perf_counter() - t) * 1000)
        size["png-tiled"].append(png_bytes / 1024)
        if k == 0:
            lossless["png-tiled"] = png_ok
        if (k + 1) % 50 == 0:
            log.log(f"  {k+1}/{len(imgs)} done")

    dense_mean = float(np.mean(size["dense"]))
    rows = []
    for name in list(CODERS) + ["png-tiled"]:
        s = float(np.mean(size[name]))
        rows.append({"coder": name, "mean_kb": round(s, 1), "mean_ms": round(float(np.mean(ms[name])), 2),
                     "reduction_pct_vs_dense": round(100 * (1 - s / dense_mean), 1),
                     "canonical_700kb_equiv": round(700 * s / dense_mean, 0),
                     "lossless_roundtrip": bool(lossless[name])})
    rows.sort(key=lambda r: r["mean_kb"])
    log.log(f"\ndense INT8 mean = {dense_mean:.1f} KB")
    log.log(f"{'coder':<12}{'KB':>8}{'%vs dense':>11}{'~700KB eq':>11}{'ms':>9}  lossless")
    for r in rows:
        log.log(f"{r['coder']:<12}{r['mean_kb']:>8.1f}{r['reduction_pct_vs_dense']:>10.1f}%"
                f"{r['canonical_700kb_equiv']:>11.0f}{r['mean_ms']:>9.2f}  {r['lossless_roundtrip']}")
    log.save_json({"n_images": len(imgs), "dense_int8_kb": round(dense_mean, 1), "coders": rows})
    log.finalize()


if __name__ == "__main__":
    main()
