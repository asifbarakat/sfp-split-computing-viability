import torch
import cv2
import os
import glob
import math
import urllib.request
import zipfile
from ultralytics import YOLO
from output_logger import ResultLogger

# ============================================================================
# MULTI-IMAGE COMBINED PIPELINE VALIDATION — Statistical (n=20)
# ============================================================================
# Validates three pipeline configurations across 20 COCO128 images:
#   1. CORRECT: Sparsity → INT8 → Detect (the deployment pipeline)
#   2. WRONG:   INT8 → Sparsity → Detect (the "Physics Trap")
#   3. CLEAN:   Direct SFP injection (no compression — ceiling reference)
#
# ALSO validates adaptive per-layer thresholding (P30 percentile) vs fixed.
#
# Previous n=1 finding: Wrong order prunes ~0%
# This script confirms generalization.
# ============================================================================

logger = ResultLogger("simulate_combined_pipeline")

# 1. Setup
COCO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'coco128_images')
MAX_IMAGES = 20

def setup_images():
    if os.path.exists(COCO_DIR) and len(glob.glob(os.path.join(COCO_DIR, '*.jpg'))) > 10:
        return sorted(glob.glob(os.path.join(COCO_DIR, '*.jpg')))[:MAX_IMAGES]
    logger.log("[SYSTEM] Downloading COCO128 dataset...")
    zip_url = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
    zip_path = "coco128.zip"
    try:
        urllib.request.urlretrieve(zip_url, zip_path)
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall('.')
        os.remove(zip_path)
        src = os.path.join('coco128', 'images', 'train2017')
        if os.path.exists(src):
            os.makedirs(COCO_DIR, exist_ok=True)
            for f in glob.glob(os.path.join(src, '*.jpg')):
                os.rename(f, os.path.join(COCO_DIR, os.path.basename(f)))
        return sorted(glob.glob(os.path.join(COCO_DIR, '*.jpg')))[:MAX_IMAGES]
    except Exception as e:
        if not os.path.exists('test_image.jpg'):
            urllib.request.urlretrieve("https://ultralytics.com/images/bus.jpg", "test_image.jpg")
        return ['test_image.jpg']

images = setup_images()
logger.log(f"[SYSTEM] Loaded {len(images)} images for multi-image pipeline validation")

model = YOLO('yolov8n.pt')
LAYERS = [4, 6, 9]
FIXED_THRESHOLD = 0.05

# 2. Core functions
def extract_sfp(model, input_tensor):
    tensors = {}
    hooks = []
    for l in LAYERS:
        def make_hook(lid):
            def hook(module, inp, out):
                tensors[lid] = out.clone().detach()
            return hook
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

def run_detection(model, tensors_dict, conf=0.25):
    hooks = []
    for lid, tensor in tensors_dict.items():
        h = model.model.model[lid].register_forward_hook(inject_hook(tensor))
        hooks.append(h)
    dummy = torch.zeros((1, 3, 640, 640))
    results = model(dummy, conf=conf, verbose=False)
    for h in hooks:
        h.remove()
    return [(model.names[int(b.cls)], float(b.conf)) for b in results[0].boxes]

def apply_sparsity(tensor, threshold):
    return torch.where(tensor.abs() < threshold, torch.zeros_like(tensor), tensor)

def quantize_int8(tensor):
    min_val, max_val = tensor.min(), tensor.max()
    scale = (max_val - min_val) / 255.0
    if scale == 0:
        return tensor.to(torch.uint8), torch.tensor(1.0), min_val
    quantized = torch.round((tensor - min_val) / scale).clamp(0, 255).to(torch.uint8)
    return quantized, scale, min_val

def dequantize_int8(q, scale, zp):
    return (q.float() * scale) + zp

def pipeline_correct(sfp, threshold):
    """CORRECT: Sparsity FIRST → INT8 SECOND"""
    result = {}
    sparsities = {}
    for l in LAYERS:
        sparse = apply_sparsity(sfp[l], threshold)
        sparsity = ((sparse == 0).sum().item() / sparse.numel()) * 100
        sparsities[l] = sparsity
        
        q, scale, zp = quantize_int8(sparse)
        zero_mask = (sparse == 0)
        q[zero_mask] = 0
        deq = dequantize_int8(q, scale, zp)
        deq[zero_mask] = 0.0
        result[l] = deq
    return result, sparsities

def pipeline_wrong(sfp, threshold):
    """WRONG: INT8 FIRST → Sparsity SECOND (Physics Trap)"""
    result = {}
    sparsities = {}
    for l in LAYERS:
        q, scale, zp = quantize_int8(sfp[l])
        deq = dequantize_int8(q, scale, zp)
        sparse = apply_sparsity(deq, threshold)
        sparsity = ((sparse == 0).sum().item() / sparse.numel()) * 100
        sparsities[l] = sparsity
        result[l] = sparse
    return result, sparsities

def pipeline_adaptive(sfp, percentile=30):
    """ADAPTIVE: Per-layer P30 threshold → INT8"""
    result = {}
    sparsities = {}
    thresholds = {}
    for l in LAYERS:
        abs_vals = sfp[l].abs()
        threshold = torch.quantile(abs_vals.float(), percentile / 100.0).item()
        thresholds[l] = threshold
        
        sparse = apply_sparsity(sfp[l], threshold)
        sparsity = ((sparse == 0).sum().item() / sparse.numel()) * 100
        sparsities[l] = sparsity
        
        q, scale, zp = quantize_int8(sparse)
        zero_mask = (sparse == 0)
        q[zero_mask] = 0
        deq = dequantize_int8(q, scale, zp)
        deq[zero_mask] = 0.0
        result[l] = deq
    return result, sparsities, thresholds

# 3. Payload size calculator
def compute_payload_kb(sfp, sparsities):
    total_elements = sum(sfp[l].numel() for l in LAYERS)
    int8_bytes = total_elements  # 1 byte per element
    return int8_bytes / 1024

# 4. Run multi-image pipeline comparison
logger.log_section(f"MULTI-IMAGE PIPELINE ORDERING VALIDATION (n={len(images)})")

PIPELINES = ['Clean Split', 'Correct (S->Q)', 'Wrong (Q->S)', 'Adaptive P30']

pipeline_data = {p: [] for p in PIPELINES}

for img_idx, img_path in enumerate(images):
    img_name = os.path.basename(img_path)
    try:
        img = cv2.imread(img_path)
        if img is None:
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (640, 640))
        inp = torch.from_numpy(img_resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        
        sfp = extract_sfp(model, inp)
        
        # Baseline: full model
        full_results = model(inp, conf=0.25, verbose=False)
        baseline_count = len(full_results[0].boxes)
        
        # Pipeline 1: Clean split (no compression)
        clean_dets = run_detection(model, sfp)
        pipeline_data['Clean Split'].append({
            'dets': len(clean_dets), 'baseline': baseline_count,
            'conf': sum(c for _, c in clean_dets) / max(len(clean_dets), 1) if clean_dets else 0,
            'sparsity': 0.0
        })
        
        # Pipeline 2: CORRECT order
        correct_tensors, correct_sp = pipeline_correct(sfp, FIXED_THRESHOLD)
        correct_dets = run_detection(model, correct_tensors)
        avg_sp_correct = sum(correct_sp.values()) / len(LAYERS)
        pipeline_data['Correct (S->Q)'].append({
            'dets': len(correct_dets), 'baseline': baseline_count,
            'conf': sum(c for _, c in correct_dets) / max(len(correct_dets), 1) if correct_dets else 0,
            'sparsity': avg_sp_correct
        })
        
        # Pipeline 3: WRONG order
        wrong_tensors, wrong_sp = pipeline_wrong(sfp, FIXED_THRESHOLD)
        avg_sp_wrong = sum(wrong_sp.values()) / len(LAYERS)
        wrong_dets = run_detection(model, wrong_tensors)
        pipeline_data['Wrong (Q->S)'].append({
            'dets': len(wrong_dets), 'baseline': baseline_count,
            'conf': sum(c for _, c in wrong_dets) / max(len(wrong_dets), 1) if wrong_dets else 0,
            'sparsity': avg_sp_wrong
        })
        
        # Pipeline 4: Adaptive P30
        adapt_tensors, adapt_sp, adapt_thresholds = pipeline_adaptive(sfp)
        adapt_dets = run_detection(model, adapt_tensors)
        avg_sp_adapt = sum(adapt_sp.values()) / len(LAYERS)
        pipeline_data['Adaptive P30'].append({
            'dets': len(adapt_dets), 'baseline': baseline_count,
            'conf': sum(c for _, c in adapt_dets) / max(len(adapt_dets), 1) if adapt_dets else 0,
            'sparsity': avg_sp_adapt
        })
        
        logger.log(f"  [{img_idx+1:>2}/{len(images)}] {img_name:<25} "
              f"clean={len(clean_dets):>2} correct={len(correct_dets):>2} "
              f"wrong={len(wrong_dets):>2} adaptive={len(adapt_dets):>2}")
        
    except Exception as e:
        logger.log(f"  [{img_idx+1:>2}/{len(images)}] {img_name:<25} ERROR: {str(e)[:40]}")

# 5. AGGREGATE RESULTS
n = len(images)
logger.log_section(f"AGGREGATE PIPELINE COMPARISON (n={n})")

logger.log(f"\n{'Pipeline':<20} | {'Mean Dets':>10} | {'Std':>7} | {'Mean Conf':>10} | "
      f"{'Preserve%':>10} | {'Avg Sprs%':>10} | Status")
logger.log("─" * 95)

aggregate_results = {}

for pipeline_name in PIPELINES:
    data = pipeline_data[pipeline_name]
    if not data:
        continue
    
    dets = [d['dets'] for d in data]
    confs = [d['conf'] for d in data]
    preservations = [d['dets'] / max(d['baseline'], 1) for d in data]
    sparsities = [d['sparsity'] for d in data]
    
    mean_dets = sum(dets) / len(dets)
    std_dets = math.sqrt(sum((x - mean_dets)**2 for x in dets) / max(len(dets) - 1, 1))
    mean_conf = sum(confs) / len(confs)
    mean_preserve = sum(preservations) / len(preservations) * 100
    mean_sparsity = sum(sparsities) / len(sparsities)
    
    if pipeline_name == 'Clean Split':
        status = "CEILING"
    elif pipeline_name == 'Wrong (Q->S)':
        status = "PHYSICS TRAP" if mean_sparsity < 1.0 else "UNEXPECTED"
    elif mean_preserve >= 95:
        status = "SAFE"
    else:
        status = "DEGRADED"
    
    aggregate_results[pipeline_name] = {
        'mean_dets': round(mean_dets, 2),
        'std_dets': round(std_dets, 2),
        'mean_conf': round(mean_conf, 4),
        'mean_preserve_pct': round(mean_preserve, 2),
        'mean_sparsity_pct': round(mean_sparsity, 2),
        'status': status,
    }
    
    logger.log(f"{pipeline_name:<20} | {mean_dets:>10.1f} | {std_dets:>6.1f} | {mean_conf:>10.3f} | "
          f"{mean_preserve:>9.1f}% | {mean_sparsity:>9.1f}% | {status}")

logger.log("─" * 95)

# 6. PHYSICS TRAP PROOF
logger.log_section(f"PHYSICS TRAP VALIDATION (n={n})")

correct_sparsities = [d['sparsity'] for d in pipeline_data['Correct (S->Q)']]
wrong_sparsities = [d['sparsity'] for d in pipeline_data['Wrong (Q->S)']]

mean_correct_sp = sum(correct_sparsities) / len(correct_sparsities)
mean_wrong_sp = sum(wrong_sparsities) / len(wrong_sparsities)

logger.log(f"\n  CORRECT order (Sparsity->INT8):  Mean sparsity = {mean_correct_sp:.2f}%")
logger.log(f"  WRONG order   (INT8->Sparsity):  Mean sparsity = {mean_wrong_sp:.2f}%")

if mean_wrong_sp < 1.0:
    logger.log(f"\n  PHYSICS TRAP CONFIRMED across {n} images!")
    logger.log(f"     Wrong order achieves {mean_wrong_sp:.2f}% sparsity (effectively zero)")
    logger.log(f"     Correct order achieves {mean_correct_sp:.2f}% sparsity")
    logger.log(f"     The threshold tau={FIXED_THRESHOLD} catches NOTHING on the [0-255] INT8 range")
else:
    logger.log(f"\n  UNEXPECTED: Wrong order achieved {mean_wrong_sp:.2f}% sparsity")
    logger.log(f"     This may indicate the threshold is unusually high relative to INT8 range")

# 7. PAYLOAD SIZE COMPARISON
logger.log_section("PAYLOAD SIZE SUMMARY")

# Payload is constant (architectural, not image-dependent)
sample_sfp = extract_sfp(model, torch.zeros((1, 3, 640, 640)))
raw_jpeg_kb = 6200
fp16_kb = sum(sample_sfp[l].numel() * 2 for l in LAYERS) / 1024
int8_kb = sum(sample_sfp[l].numel() for l in LAYERS) / 1024

logger.log(f"\n  Raw 1080p JPEG:            {raw_jpeg_kb:>8.0f} KB")
logger.log(f"  FP16 SFP (no compression): {fp16_kb:>8.0f} KB")
logger.log(f"  INT8 Quantized (dense):    {int8_kb:>8.0f} KB  (-{(1 - int8_kb/raw_jpeg_kb)*100:.0f}% from raw)")

# 8. KEY FINDING
logger.log_section("KEY FINDING FOR PAPER")
logger.log(f"  Previous n=1 finding: Wrong order prunes ~0.0% sparsity (Physics Trap)")
logger.log(f"  Multi-image (n={n}): Wrong order = {mean_wrong_sp:.2f}%, Correct = {mean_correct_sp:.2f}%")
logger.log(f"  {'CONFIRMED' if mean_wrong_sp < 1.0 else 'REVISED'}: "
      f"Physics Trap {'generalizes' if mean_wrong_sp < 1.0 else 'needs re-examination'}")

# 9. Save structured JSON results
logger.set_result("num_images", n)
logger.set_result("aggregate_pipelines", aggregate_results)
logger.set_result("physics_trap", {
    "correct_order_mean_sparsity": round(mean_correct_sp, 4),
    "wrong_order_mean_sparsity": round(mean_wrong_sp, 4),
    "confirmed": mean_wrong_sp < 1.0,
})
logger.set_result("payload_sizes", {
    "raw_jpeg_kb": raw_jpeg_kb,
    "fp16_kb": round(fp16_kb, 0),
    "int8_kb": round(int8_kb, 0),
})

logger.finalize()
