"""
COCO val2017 Large-Scale Validation
====================================
Validates the SFP pipeline (Sparsity 0.05 → INT8) across 5,000 COCO val2017 images.
Produces paper-ready statistics: mAP@50, mAP@50:95, per-image fidelity, and detection
preservation rate with 95% confidence intervals.

Output: validate_coco_val2017_results.txt (structured, paper-ready)

Usage:
    python validate_coco_val2017.py                  # Full 5000 images
    python validate_coco_val2017.py --limit 500      # Quick test on 500 images
    python validate_coco_val2017.py --limit 1000     # Medium run on 1000 images
"""

import torch
import numpy as np
import os
import sys
import time
import json
from pathlib import Path
from datetime import datetime

# ── CONFIG ──────────────────────────────────────────────────────────────────────
SPARSITY_THRESHOLD = 0.05
LAYERS = [4, 6, 9]
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.5
RESULTS_FILE = "validate_coco_val2017_results.txt"
JSON_FILE = "validate_coco_val2017_results.json"

# ── PARSE ARGS ──────────────────────────────────────────────────────────────────
limit = None
for i, arg in enumerate(sys.argv):
    if arg == "--limit" and i + 1 < len(sys.argv):
        limit = int(sys.argv[i + 1])

# ── DOWNLOAD COCO VAL2017 ──────────────────────────────────────────────────────
print("=" * 70)
print("COCO val2017 Large-Scale Validation")
print("=" * 70)

try:
    from ultralytics import YOLO
    from ultralytics.data.utils import check_det_dataset
except ImportError:
    print("ERROR: pip install ultralytics")
    sys.exit(1)

# Download dataset via Ultralytics (handles caching)
print("\n[1/6] Downloading/locating COCO val2017 dataset...")
try:
    dataset_info = check_det_dataset("coco.yaml")
    val_path = Path(dataset_info.get("val", ""))
    if not val_path.exists():
        # Fallback: try coco128 for testing
        print("WARNING: Full COCO val2017 not found. Trying coco128 as fallback...")
        dataset_info = check_det_dataset("coco128.yaml")
        val_path = Path(dataset_info.get("val", ""))
except Exception as e:
    print(f"ERROR downloading dataset: {e}")
    print("Try: yolo detect val model=yolov8n.pt data=coco.yaml  (to trigger download)")
    sys.exit(1)

# Collect image paths
import glob

image_paths = []
if val_path.is_file() and val_path.suffix == '.txt':
    # Ultralytics coco.yaml provides a text file with paths
    with open(val_path, 'r') as f:
        lines = f.read().strip().splitlines()
        for line in lines:
            # Lines might be relative like './images/val2017/000000000139.jpg'
            # Resolve against dataset parent dir
            dataset_dir = val_path.parent
            img_p = line.replace('./', '')
            full_p = dataset_dir / img_p
            if full_p.exists():
                image_paths.append(str(full_p))
            else:
                # Try just replacing 'val2017.txt' with 'images/val2017'
                alt_p = val_path.parent / "images" / "val2017" / Path(line).name
                if alt_p.exists():
                    image_paths.append(str(alt_p))

if not image_paths:
    # Fallback brute force
    images_dir = val_path.parent / "images" / "val2017"
    image_extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp"]
    for ext in image_extensions:
        image_paths.extend(glob.glob(str(images_dir / ext)))
        
image_paths = list(set(image_paths))
image_paths.sort()

if limit:
    image_paths = image_paths[:limit]

total_images = len(image_paths)
print(f"Found {total_images} images in {val_path}")
if total_images == 0:
    print("ERROR: No images found!")
    sys.exit(1)

# ── LOAD MODEL ──────────────────────────────────────────────────────────────────
print("\n[2/6] Loading YOLOv8n...")
model = YOLO("yolov8n.pt")

# ── PIPELINE FUNCTIONS ──────────────────────────────────────────────────────────
def extract_sfp(model, img_path):
    """Extract SFP tensors at layers 4, 6, 9."""
    tensors = {}
    hooks = []
    for layer_id in LAYERS:
        def make_hook(lid):
            def hook(module, inp, out):
                tensors[lid] = out.clone().detach()
            return hook
        h = model.model.model[layer_id].register_forward_hook(make_hook(layer_id))
        hooks.append(h)
    results = model(img_path, verbose=False, conf=CONF_THRESHOLD)
    for h in hooks:
        h.remove()
    return tensors, results

def apply_sparsity(tensor, threshold):
    """Zero out activations below threshold."""
    return torch.where(tensor.abs() < threshold, torch.zeros_like(tensor), tensor)

def quantize_int8(tensor):
    """Per-tensor min-max INT8 quantization with zero-mask preservation."""
    zero_mask = (tensor == 0)
    min_val, max_val = tensor.min().item(), tensor.max().item()
    scale = (max_val - min_val) / 255.0 if max_val != min_val else 1.0
    quantized = torch.round((tensor - min_val) / scale).clamp(0, 255).to(torch.uint8)
    dequantized = quantized.float() * scale + min_val
    dequantized[zero_mask] = 0.0
    return dequantized, quantized, scale, min_val

def inject_and_detect(model, sfp_tensors, img_path):
    """Inject compressed SFP into model and run detection."""
    hooks = []
    for layer_id in LAYERS:
        def make_inject_hook(lid, tensor):
            def hook(module, inp, out):
                return tensor
            return hook
        h = model.model.model[layer_id].register_forward_hook(
            make_inject_hook(layer_id, sfp_tensors[layer_id])
        )
        hooks.append(h)
    results = model(img_path, verbose=False, conf=CONF_THRESHOLD)
    for h in hooks:
        h.remove()
    return results

def compute_iou(box1, box2):
    """Compute IoU between two [x1,y1,x2,y2] boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0

def compute_fidelity(baseline_results, pipeline_results):
    """Compute detection fidelity with IoU-based matching."""
    base_boxes = baseline_results[0].boxes
    pipe_boxes = pipeline_results[0].boxes

    n_base = len(base_boxes)
    n_pipe = len(pipe_boxes)

    if n_base == 0:
        return 1.0 if n_pipe == 0 else 0.5, n_base, n_pipe, 0.0

    # Count ratio (40%)
    count_ratio = min(n_pipe, n_base) / n_base if n_base > 0 else 1.0

    # IoU-based matching (40%)
    matched = 0
    conf_deltas = []
    used = set()
    base_xyxy = base_boxes.xyxy.cpu().numpy()
    pipe_xyxy = pipe_boxes.xyxy.cpu().numpy() if n_pipe > 0 else np.array([])
    base_cls = base_boxes.cls.cpu().numpy()
    pipe_cls = pipe_boxes.cls.cpu().numpy() if n_pipe > 0 else np.array([])
    base_conf = base_boxes.conf.cpu().numpy()
    pipe_conf = pipe_boxes.conf.cpu().numpy() if n_pipe > 0 else np.array([])

    for i in range(n_base):
        best_iou = 0
        best_j = -1
        for j in range(n_pipe):
            if j in used:
                continue
            if base_cls[i] != pipe_cls[j]:
                continue
            iou = compute_iou(base_xyxy[i], pipe_xyxy[j])
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_iou >= IOU_THRESHOLD and best_j >= 0:
            matched += 1
            used.add(best_j)
            conf_deltas.append(abs(base_conf[i] - pipe_conf[best_j]))

    match_ratio = matched / n_base if n_base > 0 else 1.0

    # Confidence preservation (20%)
    avg_conf_delta = np.mean(conf_deltas) if conf_deltas else 0.0
    conf_score = max(0, 1.0 - avg_conf_delta * 10)

    fidelity = 0.4 * count_ratio + 0.4 * match_ratio + 0.2 * conf_score
    return fidelity, n_base, n_pipe, avg_conf_delta

# ── RUN VALIDATION ──────────────────────────────────────────────────────────────
print(f"\n[3/6] Running baseline detection on {total_images} images...")
print(f"       Sparsity threshold: {SPARSITY_THRESHOLD}")
print(f"       Quantization: INT8 (per-tensor min-max)")
print(f"       Confidence threshold: {CONF_THRESHOLD}")

fidelities = []
base_det_counts = []
pipe_det_counts = []
conf_deltas_all = []
perfect_matches = 0
high_fidelity = 0   # >= 90%
total_base_dets = 0
total_pipe_dets = 0
failed_images = []

start_time = time.time()

for idx, img_path in enumerate(image_paths):
    try:
        # Step 1: Baseline detection
        sfp_raw, baseline = extract_sfp(model, img_path)

        # Step 2: Apply sparsity + INT8
        sfp_compressed = {}
        for l in LAYERS:
            sparse = apply_sparsity(sfp_raw[l], SPARSITY_THRESHOLD)
            deq, _, _, _ = quantize_int8(sparse)
            sfp_compressed[l] = deq

        # Step 3: Inject and detect
        pipeline = inject_and_detect(model, sfp_compressed, img_path)

        # Step 4: Compute fidelity
        fid, n_base, n_pipe, conf_d = compute_fidelity(baseline, pipeline)
        fidelities.append(fid)
        base_det_counts.append(n_base)
        pipe_det_counts.append(n_pipe)
        conf_deltas_all.append(conf_d)
        total_base_dets += n_base
        total_pipe_dets += n_pipe

        if n_base == n_pipe and fid >= 0.99:
            perfect_matches += 1
        if fid >= 0.90:
            high_fidelity += 1

    except Exception as e:
        failed_images.append((img_path, str(e)))
        continue

    # Progress
    if (idx + 1) % 100 == 0 or idx == 0:
        elapsed = time.time() - start_time
        fps = (idx + 1) / elapsed
        eta = (total_images - idx - 1) / fps if fps > 0 else 0
        print(f"  [{idx+1:5d}/{total_images}] "
              f"Fidelity={fid:.3f} | "
              f"Dets: {n_base}→{n_pipe} | "
              f"FPS: {fps:.1f} | "
              f"ETA: {eta/60:.1f}m")

elapsed_total = time.time() - start_time
n_valid = len(fidelities)

# ── COMPUTE STATISTICS ──────────────────────────────────────────────────────────
print(f"\n[4/6] Computing statistics over {n_valid} images...")

fidelities = np.array(fidelities)
base_det_counts = np.array(base_det_counts)
pipe_det_counts = np.array(pipe_det_counts)
conf_deltas_all = np.array(conf_deltas_all)

mean_fid = np.mean(fidelities)
std_fid = np.std(fidelities, ddof=1)
ci95_fid = 1.96 * std_fid / np.sqrt(n_valid)

mean_conf_d = np.mean(conf_deltas_all)
std_conf_d = np.std(conf_deltas_all, ddof=1)

preservation_rate = total_pipe_dets / total_base_dets if total_base_dets > 0 else 0
high_fid_pct = high_fidelity / n_valid * 100
perfect_pct = perfect_matches / n_valid * 100

# ── mAP EVALUATION ──────────────────────────────────────────────────────────────
print("\n[5/6] Running mAP@50 evaluation...")
print("       (Baseline vs Pipeline on COCO val)")

try:
    # Baseline mAP
    baseline_metrics = model.val(data="coco.yaml", split="val", verbose=False, conf=CONF_THRESHOLD, workers=0)
    baseline_map50 = baseline_metrics.box.map50
    baseline_map5095 = baseline_metrics.box.map

    # Pipeline mAP (with hooks injecting sparsity+INT8 compressed tensors)
    def pipeline_hook_factory(layer_id, threshold):
        def hook(module, inp, out):
            sparse = torch.where(out.abs() < threshold, torch.zeros_like(out), out)
            zero_mask = (sparse == 0)
            min_val, max_val = sparse.min().item(), sparse.max().item()
            scale = (max_val - min_val) / 255.0 if max_val != min_val else 1.0
            quantized = torch.round((sparse - min_val) / scale).clamp(0, 255).to(torch.uint8)
            dequantized = quantized.float() * scale + min_val
            dequantized[zero_mask] = 0.0
            return dequantized
        return hook

    hooks = []
    for l in LAYERS:
        h = model.model.model[l].register_forward_hook(
            pipeline_hook_factory(l, SPARSITY_THRESHOLD)
        )
        hooks.append(h)

    pipe_metrics = model.val(data="coco.yaml", split="val", verbose=False, conf=CONF_THRESHOLD, workers=0)
    pipe_map50 = pipe_metrics.box.map50
    pipe_map5095 = pipe_metrics.box.map

    for h in hooks:
        h.remove()

    map_available = True
except Exception as e:
    print(f"  mAP evaluation failed: {e}")
    print("  (This may require the full COCO val2017 labels. Skipping mAP.)")
    map_available = False
    baseline_map50 = baseline_map5095 = pipe_map50 = pipe_map5095 = "N/A"

# ── WRITE RESULTS ───────────────────────────────────────────────────────────────
print(f"\n[6/6] Writing results to {RESULTS_FILE}...")

timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

with open(RESULTS_FILE, "w", encoding="utf-8") as f:
    f.write("=" * 70 + "\n")
    f.write("COCO val2017 LARGE-SCALE VALIDATION RESULTS\n")
    f.write("=" * 70 + "\n")
    f.write(f"Timestamp: {timestamp}\n")
    f.write(f"Dataset: COCO val2017 ({total_images} images attempted, {n_valid} successful)\n")
    f.write(f"Model: YOLOv8n (yolov8n.pt)\n")
    f.write(f"Pipeline: Sparsity({SPARSITY_THRESHOLD}) → INT8\n")
    f.write(f"Confidence Threshold: {CONF_THRESHOLD}\n")
    f.write(f"IoU Matching Threshold: {IOU_THRESHOLD}\n")
    f.write(f"Total Runtime: {elapsed_total:.1f}s ({elapsed_total/60:.1f}m)\n")
    f.write(f"Failed Images: {len(failed_images)}\n")
    f.write("\n")

    f.write("-" * 70 + "\n")
    f.write("DETECTION FIDELITY (Paper Table: Multi-Image Validation)\n")
    f.write("-" * 70 + "\n")
    f.write(f"Mean Fidelity:           {mean_fid:.4f} ± {std_fid:.4f}\n")
    f.write(f"95% Confidence Interval: [{mean_fid - ci95_fid:.4f}, {mean_fid + ci95_fid:.4f}]\n")
    f.write(f"Median Fidelity:         {np.median(fidelities):.4f}\n")
    f.write(f"Min Fidelity:            {np.min(fidelities):.4f}\n")
    f.write(f"Max Fidelity:            {np.max(fidelities):.4f}\n")
    f.write("\n")

    f.write("-" * 70 + "\n")
    f.write("DETECTION PRESERVATION\n")
    f.write("-" * 70 + "\n")
    f.write(f"Total Baseline Detections: {total_base_dets}\n")
    f.write(f"Total Pipeline Detections: {total_pipe_dets}\n")
    f.write(f"Preservation Rate:         {preservation_rate:.4f} ({preservation_rate*100:.1f}%)\n")
    f.write(f"Perfect Match Images:      {perfect_matches}/{n_valid} ({perfect_pct:.1f}%)\n")
    f.write(f"High Fidelity (≥90%):      {high_fidelity}/{n_valid} ({high_fid_pct:.1f}%)\n")
    f.write("\n")

    f.write("-" * 70 + "\n")
    f.write("CONFIDENCE PRESERVATION\n")
    f.write("-" * 70 + "\n")
    f.write(f"Mean Confidence Delta:     {mean_conf_d:.6f}\n")
    f.write(f"Std Confidence Delta:      {std_conf_d:.6f}\n")
    f.write("\n")

    if map_available:
        f.write("-" * 70 + "\n")
        f.write("mAP EVALUATION (COCO-Standard Metrics)\n")
        f.write("-" * 70 + "\n")
        f.write(f"Baseline mAP@50:         {baseline_map50:.4f}\n")
        f.write(f"Pipeline mAP@50:         {pipe_map50:.4f}\n")
        f.write(f"mAP@50 Delta:            {abs(pipe_map50 - baseline_map50):.4f}\n")
        f.write(f"Baseline mAP@50:95:      {baseline_map5095:.4f}\n")
        f.write(f"Pipeline mAP@50:95:      {pipe_map5095:.4f}\n")
        f.write(f"mAP@50:95 Delta:         {abs(pipe_map5095 - baseline_map5095):.4f}\n")
        f.write("\n")

    f.write("-" * 70 + "\n")
    f.write("PER-IMAGE STATISTICS\n")
    f.write("-" * 70 + "\n")
    f.write(f"Mean Baseline Dets/Image:  {np.mean(base_det_counts):.2f} ± {np.std(base_det_counts, ddof=1):.2f}\n")
    f.write(f"Mean Pipeline Dets/Image:  {np.mean(pipe_det_counts):.2f} ± {np.std(pipe_det_counts, ddof=1):.2f}\n")
    f.write("\n")

    f.write("=" * 70 + "\n")
    f.write("PAPER-READY SUMMARY TABLE ROW\n")
    f.write("=" * 70 + "\n")
    f.write(f"| COCO val2017 (n={n_valid}) | {mean_fid:.1%} ± {ci95_fid:.1%} | "
            f"{total_pipe_dets}/{total_base_dets} ({preservation_rate:.1%}) | "
            f"{mean_conf_d:.4f} | {high_fid_pct:.0f}% |\n")

# Also save as JSON for easy parsing
results_json = {
    "timestamp": timestamp,
    "dataset": "COCO val2017",
    "n_images": n_valid,
    "pipeline": f"Sparsity({SPARSITY_THRESHOLD}) + INT8",
    "mean_fidelity": float(mean_fid),
    "std_fidelity": float(std_fid),
    "ci95_fidelity": float(ci95_fid),
    "preservation_rate": float(preservation_rate),
    "total_baseline_detections": int(total_base_dets),
    "total_pipeline_detections": int(total_pipe_dets),
    "mean_confidence_delta": float(mean_conf_d),
    "perfect_match_rate": float(perfect_pct / 100),
    "high_fidelity_rate": float(high_fid_pct / 100),
    "runtime_seconds": float(elapsed_total),
}
if map_available:
    results_json["baseline_map50"] = float(baseline_map50)
    results_json["pipeline_map50"] = float(pipe_map50)
    results_json["baseline_map5095"] = float(baseline_map5095)
    results_json["pipeline_map5095"] = float(pipe_map5095)

with open(JSON_FILE, "w", encoding="utf-8") as f:
    json.dump(results_json, f, indent=2)

# ── PRINT SUMMARY ──────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("RESULTS SUMMARY")
print("=" * 70)
print(f"Images validated:        {n_valid}")
print(f"Mean Fidelity:           {mean_fid:.4f} ± {std_fid:.4f}")
print(f"95% CI:                  [{mean_fid - ci95_fid:.4f}, {mean_fid + ci95_fid:.4f}]")
print(f"Preservation Rate:       {total_pipe_dets}/{total_base_dets} ({preservation_rate:.1%})")
print(f"High Fidelity (≥90%):    {high_fidelity}/{n_valid} ({high_fid_pct:.1f}%)")
print(f"Mean Confidence Δ:       {mean_conf_d:.6f}")
if map_available:
    print(f"Baseline mAP@50:         {baseline_map50:.4f}")
    print(f"Pipeline mAP@50:         {pipe_map50:.4f}")
    print(f"Baseline mAP@50:95:      {baseline_map5095:.4f}")
    print(f"Pipeline mAP@50:95:      {pipe_map5095:.4f}")
print(f"\nResults saved to: {RESULTS_FILE}")
print(f"JSON saved to:    {JSON_FILE}")
print("=" * 70)
