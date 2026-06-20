import torch
import cv2
import os
import glob
import math
from ultralytics import YOLO
from output_logger import ResultLogger

# ============================================================================
# VISDRONE SPARSITY THRESHOLD SWEEP — Surveillance Domain (n=20)
# ============================================================================
# Sweeps tau from 0.00 to 0.50 on VisDrone images to find the optimal
# sparsity threshold for aerial surveillance scenes with tiny objects.
# Protocol mirrors COCO sweep exactly for 1:1 comparison.
# ============================================================================

logger = ResultLogger("visdrone_threshold_sweep")

# 1. Setup
VISDRONE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'visdrone_images')
MAX_IMAGES = 20

MODEL_PATH = os.environ.get(
    "VISDRONE_WEIGHTS",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", "visdrone_yolov8n.pt"),
)

def setup_images():
    """Load VisDrone validation images."""
    if not os.path.exists(VISDRONE_DIR):
        logger.log(f"[ERROR] VisDrone images directory not found: {VISDRONE_DIR}")
        return []
    imgs = sorted(glob.glob(os.path.join(VISDRONE_DIR, '*.jpg')))
    return imgs[:MAX_IMAGES]

images = setup_images()
logger.log(f"[SYSTEM] Loaded {len(images)} VisDrone images for threshold sweep")

if not images:
    logger.log("[FATAL] No images available. Exiting.")
    logger.finalize()
    exit(1)

# 2. Load VisDrone-tuned model
logger.log("[SYSTEM] Loading VisDrone-tuned YOLOv8n...")
if not os.path.exists(MODEL_PATH):
    logger.log(f"[ERROR] Model weights not found: {MODEL_PATH}")
    logger.finalize()
    exit(1)

model = YOLO(MODEL_PATH)
logger.log(f"[SYSTEM] Model classes: {list(model.names.values())}")
LAYERS = [4, 6, 9]

# 3. Core functions
def apply_sparsity(tensor, threshold):
    return torch.where(tensor.abs() < threshold, torch.zeros_like(tensor), tensor)

def quantize_int8(tensor):
    min_val = tensor.min()
    max_val = tensor.max()
    scale = (max_val - min_val) / 255.0
    if scale == 0:
        return tensor.to(torch.uint8), torch.tensor(1.0), min_val
    quantized = torch.round((tensor - min_val) / scale).clamp(0, 255).to(torch.uint8)
    return quantized, scale, min_val

def dequantize_int8(quantized, scale, zero_point):
    return (quantized.float() * scale) + zero_point

def extract_sfp(model, input_tensor, layers):
    tensors = {}
    hooks = []
    def make_hook(lid):
        def hook(module, inp, out):
            tensors[lid] = out.clone().detach()
        return hook
    for l in layers:
        h = model.model.model[l].register_forward_hook(make_hook(l))
        hooks.append(h)
    _ = model(input_tensor, verbose=False)
    for h in hooks:
        h.remove()
    return tensors

def inject_hook(tensor_data):
    def hook(module, input, output):
        return tensor_data
    return hook

def run_detection(model, tensors_dict, conf_threshold=0.25):
    hooks = []
    for layer_id, tensor in tensors_dict.items():
        h = model.model.model[layer_id].register_forward_hook(inject_hook(tensor))
        hooks.append(h)
    dummy_img = torch.zeros((1, 3, 640, 640))
    results = model(dummy_img, conf=conf_threshold, verbose=False)
    for h in hooks:
        h.remove()
    detections = []
    for box in results[0].boxes:
        class_name = model.names[int(box.cls)]
        confidence = float(box.conf)
        detections.append((class_name, confidence))
    return detections

def compress_and_detect(model, clean_tensors, threshold, layers):
    processed = {}
    layer_sparsities = {}
    for l in layers:
        sparse_fp = apply_sparsity(clean_tensors[l], threshold)
        sparsity_pct = ((sparse_fp == 0).sum().item() / sparse_fp.numel()) * 100
        layer_sparsities[l] = sparsity_pct
        q_tensor, scale, zp = quantize_int8(sparse_fp)
        zero_mask = (sparse_fp == 0)
        q_tensor[zero_mask] = 0
        processed[l] = dequantize_int8(q_tensor, scale, zp)
        processed[l][zero_mask] = 0.0
    detections = run_detection(model, processed)
    avg_sparsity = sum(layer_sparsities.values()) / len(layers)
    return detections, avg_sparsity, layer_sparsities

# 4. THRESHOLDS to sweep
THRESHOLDS = [0.0, 0.01, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.30, 0.50]

# 5. Run multi-image sweep
logger.log_section(f"VISDRONE SPARSITY THRESHOLD SWEEP (n={len(images)})")

sweep_data = {t: [] for t in THRESHOLDS}
baseline_data = []

logger.log(f"\nProcessing {len(images)} images across {len(THRESHOLDS)} thresholds...")
logger.log(f"({'='*95})\n")

for img_idx, img_path in enumerate(images):
    img_name = os.path.basename(img_path)
    try:
        img = cv2.imread(img_path)
        if img is None:
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (640, 640))
        inp = torch.from_numpy(img_resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        
        sfp = extract_sfp(model, inp, LAYERS)
        
        full_results = model(inp, conf=0.25, verbose=False)
        baseline_count = len(full_results[0].boxes)
        baseline_confs = [float(b.conf) for b in full_results[0].boxes]
        baseline_avg_conf = sum(baseline_confs) / max(len(baseline_confs), 1) if baseline_confs else 0
        baseline_data.append({'count': baseline_count, 'avg_conf': baseline_avg_conf})
        
        for thresh in THRESHOLDS:
            detections, avg_sparsity, layer_sp = compress_and_detect(model, sfp, thresh, LAYERS)
            det_count = len(detections)
            avg_conf = sum(c for _, c in detections) / max(det_count, 1) if det_count > 0 else 0
            preserved = min(det_count, baseline_count) / max(baseline_count, 1) if baseline_count > 0 else (1.0 if det_count == 0 else 0.0)
            
            sweep_data[thresh].append({
                'image': img_name,
                'baseline_count': baseline_count,
                'det_count': det_count,
                'avg_conf': avg_conf,
                'avg_sparsity': avg_sparsity,
                'preservation': preserved,
                'layer_sparsities': layer_sp,
            })
        
        logger.log(f"  [{img_idx+1:>2}/{len(images)}] {img_name:<25} baseline={baseline_count} dets")
    except Exception as e:
        logger.log(f"  [{img_idx+1:>2}/{len(images)}] {img_name:<25} ERROR: {str(e)[:40]}")

# 6. AGGREGATE RESULTS
n = len(images)
logger.log_section(f"AGGREGATE RESULTS (n={n} images, mean +/- std)")

logger.log(f"\n{'Threshold':>10} | {'Mean Dets':>10} | {'Std':>7} | {'Mean Conf':>10} | {'Std':>7} | "
      f"{'Preserve%':>10} | {'Avg Sprs%':>10} | Status")
logger.log("─" * 95)

summary_rows = []

for thresh in THRESHOLDS:
    data = sweep_data[thresh]
    if not data:
        continue
    
    det_counts = [d['det_count'] for d in data]
    confs = [d['avg_conf'] for d in data]
    preservations = [d['preservation'] for d in data]
    sparsities = [d['avg_sparsity'] for d in data]
    
    mean_dets = sum(det_counts) / len(det_counts)
    std_dets = math.sqrt(sum((x - mean_dets)**2 for x in det_counts) / max(len(det_counts) - 1, 1))
    mean_conf = sum(confs) / len(confs)
    std_conf = math.sqrt(sum((x - mean_conf)**2 for x in confs) / max(len(confs) - 1, 1))
    mean_preserve = sum(preservations) / len(preservations) * 100
    mean_sparsity = sum(sparsities) / len(sparsities)
    
    if mean_preserve >= 95:
        status = "SAFE"
    elif mean_preserve >= 85:
        status = "MARGINAL"
    elif mean_preserve >= 60:
        status = "DEGRADED"
    elif mean_preserve > 0:
        status = "CRITICAL"
    else:
        status = "DEAD"
    
    row = {
        'threshold': thresh,
        'mean_dets': mean_dets,
        'std_dets': std_dets,
        'mean_conf': mean_conf,
        'std_conf': std_conf,
        'mean_preserve': mean_preserve,
        'mean_sparsity': mean_sparsity,
        'status': status,
    }
    summary_rows.append(row)
    
    logger.log(f"{thresh:>10.2f} | {mean_dets:>10.1f} | {std_dets:>6.1f} | {mean_conf:>10.3f} | {std_conf:>6.3f} | "
          f"{mean_preserve:>9.1f}% | {mean_sparsity:>9.1f}% | {status}")

logger.log("─" * 95)

# 7. CLIFF ANALYSIS
logger.log_section(f"VISDRONE CLIFF ANALYSIS (n={n})")

safe_rows = [r for r in summary_rows if r['mean_preserve'] >= 95]
optimal = safe_rows[-1] if safe_rows else summary_rows[0]

cliff_rows = [r for r in summary_rows if r['mean_preserve'] < 85]
cliff = cliff_rows[0] if cliff_rows else None

logger.log(f"\n  OPTIMAL SAFE THRESHOLD: tau = {optimal['threshold']:.2f}")
logger.log(f"     -> Mean Detections: {optimal['mean_dets']:.1f} +/- {optimal['std_dets']:.1f}")
logger.log(f"     -> Mean Confidence: {optimal['mean_conf']:.3f} +/- {optimal['std_conf']:.3f}")
logger.log(f"     -> Detection Preservation: {optimal['mean_preserve']:.1f}%")
logger.log(f"     -> Average Sparsity: {optimal['mean_sparsity']:.1f}%")

if cliff:
    logger.log(f"\n  VISDRONE CLIFF AT: tau = {cliff['threshold']:.2f}")
    logger.log(f"     -> Detection Preservation drops to {cliff['mean_preserve']:.1f}%")
    logger.log(f"     -> Mean Detections: {cliff['mean_dets']:.1f} +/- {cliff['std_dets']:.1f}")
else:
    logger.log(f"\n  No cliff detected — all thresholds maintained >=85% preservation")

# 8. Per-layer breakdown
logger.log_section(f"PER-LAYER SPARSITY BREAKDOWN (Mean across {n} images)")

logger.log(f"\n{'Threshold':>10} | {'L4 Sprs%':>10} | {'L6 Sprs%':>10} | {'L9 Sprs%':>10} | {'Avg Sprs%':>10}")
logger.log("─" * 60)

layer_breakdown = []
for thresh in THRESHOLDS:
    data = sweep_data[thresh]
    if not data:
        continue
    l4_mean = sum(d['layer_sparsities'][4] for d in data) / len(data)
    l6_mean = sum(d['layer_sparsities'][6] for d in data) / len(data)
    l9_mean = sum(d['layer_sparsities'][9] for d in data) / len(data)
    avg = (l4_mean + l6_mean + l9_mean) / 3
    layer_breakdown.append({
        'threshold': thresh, 'L4': round(l4_mean, 2), 'L6': round(l6_mean, 2),
        'L9': round(l9_mean, 2), 'avg': round(avg, 2),
    })
    logger.log(f"{thresh:>10.2f} | {l4_mean:>9.1f}% | {l6_mean:>9.1f}% | {l9_mean:>9.1f}% | {avg:>9.1f}%")

logger.log("─" * 60)

# 9. Baseline & Key Finding
total_baseline_dets = sum(d['count'] for d in baseline_data)
mean_baseline = total_baseline_dets / len(baseline_data)
logger.log(f"\nBaseline Stats: {total_baseline_dets} total detections across {n} images "
      f"(mean: {mean_baseline:.1f} per image)")

logger.log_section("KEY FINDING — COCO vs VISDRONE COMPARISON")
logger.log(f"   COCO result:     Safe threshold = 0.15, cliff at 0.30")
logger.log(f"   VisDrone result:  Safe threshold = {optimal['threshold']:.2f}, "
      f"cliff {'at ' + str(cliff['threshold']) if cliff else 'not reached'}")
logger.log(f"   {'THRESHOLD SHIFT DETECTED' if optimal['threshold'] < 0.15 else 'THRESHOLD STABLE'}: "
      f"VisDrone tiny objects {'require lower tau' if optimal['threshold'] < 0.05 else 'are preserved at current tau'}")

# 10. Save JSON
logger.set_result("dataset", "VisDrone-DET")
logger.set_result("num_images", n)
logger.set_result("thresholds_tested", THRESHOLDS)
logger.set_result("summary_table", summary_rows)
logger.set_result("layer_breakdown", layer_breakdown)
logger.set_result("baseline_stats", {
    "total_detections": total_baseline_dets,
    "mean_per_image": round(mean_baseline, 2),
})
logger.set_result("optimal_threshold", {
    "tau": optimal['threshold'],
    "mean_dets": optimal['mean_dets'],
    "mean_preserve_pct": optimal['mean_preserve'],
    "mean_sparsity_pct": optimal['mean_sparsity'],
})
if cliff:
    logger.set_result("cliff_threshold", {
        "tau": cliff['threshold'],
        "mean_preserve_pct": cliff['mean_preserve'],
    })
logger.set_result("key_finding", f"Safe threshold = {optimal['threshold']:.2f}, cliff {'at ' + str(cliff['threshold']) if cliff else 'not reached'}")

logger.finalize()
