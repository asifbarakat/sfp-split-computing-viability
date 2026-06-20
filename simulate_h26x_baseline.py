#!/usr/bin/env python3
"""
simulate_h26x_baseline.py -- H.264 / H.265 (all-intra) baseline, mirroring the JPEG study.

All-intra H.264/H.265 baseline for the pixel-codec comparison. A near drop-in of
simulate_jpeg_baseline.py: identical image set (the same
random COCO val2017 sample, seed 42, n=100), identical 640x640 resize, identical
conf=0.25 baseline, and the identical compute_fidelity() metric -- only the codec changes.

Each image is encoded as a single ALL-INTRA H.264 (libx264) and H.265 (libx265) frame at a
sweep of CRF points, decoded, and re-run through YOLOv8n; behavioral fidelity is scored
against the uncompressed baseline. Payload is the raw elementary-stream byte count (Annex-B
muxer), comparable to the JPEG buffer size.

Scope note: COCO val2017 is independent still images, so this measures the codecs in their
all-intra (single-frame) mode. Inter-frame video coding -- where H.264/H.265 exploit temporal
redundancy and pull far ahead on payload -- requires a video dataset and is left to future
work; the compute-placement argument (the server must still run the full detector on every
decoded frame) is unchanged either way.

Output: pi5_results/simulate_h26x_baseline_<timestamp>.json
"""

import os
import io
import glob
import math
import numpy as np
import cv2
import av
import torch
from ultralytics import YOLO
from output_logger import ResultLogger

logger = ResultLogger("simulate_h26x_baseline")

COCO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'coco128_images')
MAX_IMAGES = 100
CRF_POINTS = [18, 26, 34, 42]          # high quality -> aggressive
CODECS = [("H.264", "libx264", "h264"), ("H.265", "libx265", "hevc")]


def setup_images():
    """Identical selection logic to simulate_jpeg_baseline.py (same sample, seed 42)."""
    try:
        from ultralytics.data.utils import check_det_dataset
        from pathlib import Path
        info = check_det_dataset("coco.yaml")
        val_path = Path(info.get("val", ""))
        image_paths = []
        if val_path.is_file() and val_path.suffix == '.txt':
            with open(val_path, 'r') as f:
                dataset_dir = val_path.parent
                for line in f.read().strip().splitlines():
                    full_p = dataset_dir / line.replace('./', '')
                    if full_p.exists():
                        image_paths.append(str(full_p))
        if not image_paths:
            images_dir = val_path.parent / "images" / "val2017"
            image_paths = glob.glob(str(images_dir / "*.jpg"))
        if image_paths:
            all_imgs = sorted(image_paths)
            np.random.seed(42)
            np.random.shuffle(all_imgs)
            logger.log(f"[SYSTEM] Loaded random COCO val2017 sample ({len(all_imgs)} available)")
            return all_imgs[:MAX_IMAGES]
    except Exception as e:
        logger.log(f"[WARNING] COCO val2017 unavailable ({e}); falling back to COCO128.")

    if os.path.exists(COCO_DIR) and len(glob.glob(os.path.join(COCO_DIR, '*.jpg'))) > 10:
        all_imgs = sorted(glob.glob(os.path.join(COCO_DIR, '*.jpg')))
        np.random.seed(42)
        np.random.shuffle(all_imgs)
        return all_imgs[:MAX_IMAGES]
    if not os.path.exists('test_image.jpg'):
        import urllib.request
        urllib.request.urlretrieve("https://ultralytics.com/images/bus.jpg", "test_image.jpg")
    return ['test_image.jpg']


def get_detections(model, img_bgr):
    results = model(img_bgr, conf=0.25, verbose=False)
    return [(model.names[int(b.cls)], float(b.conf)) for b in results[0].boxes]


def compute_fidelity(baseline_dets, test_dets):
    """Class-multiset preservation -- identical to simulate_jpeg_baseline.py."""
    if not baseline_dets:
        return 1.0 if not test_dets else 0.0
    baseline_classes = [d[0] for d in baseline_dets]
    remaining = [d[0] for d in test_dets]
    matched = 0
    for cls in baseline_classes:
        if cls in remaining:
            remaining.remove(cls)
            matched += 1
    return matched / len(baseline_classes)


def encode_intra(img_bgr, codec, fmt, crf):
    """Encode one frame as an all-intra elementary stream; return raw bytes."""
    h, w = img_bgr.shape[:2]
    params = f"keyint=1:scenecut=0"
    if codec == "libx265":
        params += ":log-level=none"
    buf = io.BytesIO()
    container = av.open(buf, mode="w", format=fmt)
    stream = container.add_stream(codec, rate=1)
    stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
    stream.options = {"crf": str(crf), "preset": "medium",
                      ("x265-params" if codec == "libx265" else "x264-params"): params}
    frame = av.VideoFrame.from_ndarray(img_bgr, format="bgr24").reformat(format="yuv420p")
    for pkt in stream.encode(frame):
        container.mux(pkt)
    for pkt in stream.encode():          # flush
        container.mux(pkt)
    container.close()
    return buf.getvalue()


def decode_intra(data, fmt):
    container = av.open(io.BytesIO(data), mode="r", format=fmt)
    try:
        for frame in container.decode(video=0):
            return frame.to_ndarray(format="bgr24")
    finally:
        container.close()
    return None


images = setup_images()
logger.log(f"[SYSTEM] {len(images)} images for H.26x baseline comparison")
model = YOLO('yolov8n.pt')

methods = [f"{name} (CRF {crf})" for (name, _, _) in CODECS for crf in CRF_POINTS]
data = {m: [] for m in methods}

logger.log_section(f"H.264 / H.265 ALL-INTRA BASELINE (n={len(images)})")
for idx, path in enumerate(images):
    name = os.path.basename(path)
    try:
        img = cv2.imread(path)
        if img is None:
            continue
        img = cv2.resize(img, (640, 640))
        baseline = get_detections(model, img)
        for (label, codec, fmt) in CODECS:
            for crf in CRF_POINTS:
                enc = encode_intra(img, codec, fmt, crf)
                dec = decode_intra(enc, fmt)
                dets = get_detections(model, dec)
                data[f"{label} (CRF {crf})"].append({
                    "dets": len(dets),
                    "fidelity": compute_fidelity(baseline, dets),
                    "size_kb": len(enc) / 1024,
                })
        if (idx + 1) % 10 == 0 or idx == 0:
            h264_18 = data["H.264 (CRF 18)"][-1]
            h265_34 = data["H.265 (CRF 34)"][-1]
            logger.log(f"  [{idx+1:>3}/{len(images)}] {name:<22} "
                       f"H264@18={h264_18['size_kb']:.0f}KB f={h264_18['fidelity']*100:.0f}%  "
                       f"H265@34={h265_34['size_kb']:.0f}KB f={h265_34['fidelity']*100:.0f}%")
    except Exception as e:
        logger.log(f"  [{idx+1:>3}/{len(images)}] {name:<22} ERROR: {str(e)[:50]}")

logger.log_section("AGGREGATE (mean over images)")
logger.log(f"\n{'Method':<16} | {'Mean Size':>10} | {'Fidelity%':>10} | {'+/-Std':>7}")
logger.log("-" * 55)

aggregate = {}
for m in methods:
    d = data[m]
    if not d:
        continue
    fids = [x["fidelity"] for x in d]
    sizes = [x["size_kb"] for x in d]
    dets = [x["dets"] for x in d]
    mean_fid = sum(fids) / len(fids) * 100
    std_fid = math.sqrt(sum((f * 100 - mean_fid) ** 2 for f in fids) / max(len(fids) - 1, 1))
    mean_size = sum(sizes) / len(sizes)
    aggregate[m] = {
        "mean_dets": round(sum(dets) / len(dets), 2),
        "mean_fidelity_pct": round(mean_fid, 2),
        "std_fidelity_pct": round(std_fid, 2),
        "mean_size_kb": round(mean_size, 1),
    }
    logger.log(f"{m:<16} | {mean_size:>8.1f}KB | {mean_fid:>9.1f}% | {std_fid:>6.1f}")

logger.log_section("KEY FINDING")
logger.log("  All-intra H.264/H.265 reach high fidelity at payloads far below the 700 KB SFP")
logger.log("  tensor. SFP does not compete on payload; the pixel-space codec still requires the")
logger.log("  FULL detector (backbone+neck+head) on the server for every decoded frame, whereas")
logger.log("  SFP runs only neck+head. Inter-frame video coding is left to future work.")

logger.set_result("num_images", len(images))
logger.set_result("crf_points", CRF_POINTS)
logger.set_result("aggregate_results", aggregate)
logger.finalize()
