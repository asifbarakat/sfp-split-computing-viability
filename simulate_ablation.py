import torch
import cv2
import os
import glob
import math
import numpy as np
import urllib.request
import zipfile
from ultralytics import YOLO
from output_logger import ResultLogger

# ============================================================================
# MULTI-IMAGE LAYER ABLATION STUDY — Statistical Robustness (n=100)
# ============================================================================
# Upgrades the single-image ablation to run across 100 COCO128 images (seed=42).
# For each image, tests 4 scenarios:
#   1. All Layers (4, 6, 9)  — Baseline
#   2. Without Layer 4       — High-resolution feature ablation
#   3. Without Layer 6       — Mid-level semantic ablation
#   4. Without Layer 9       — Deep context ablation
#
# Reports: % of images where each layer is mandatory, mean detection
# preservation, and per-class breakdown of losses.
#
# Previous n=1 finding: All 3 layers mandatory; removing any one = death
# This script validates whether that finding holds across diverse scenes.
# ============================================================================

logger = ResultLogger("simulate_ablation")

# 1. Setup COCO128 loader
COCO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'coco128_images')
MAX_IMAGES = 100

def setup_images():
    # Attempt to load official COCO val2017 first
    try:
        from ultralytics.data.utils import check_det_dataset
        from pathlib import Path
        dataset_info = check_det_dataset("coco.yaml")
        val_path = Path(dataset_info.get("val", ""))
        
        image_paths = []
        if val_path.is_file() and val_path.suffix == '.txt':
            with open(val_path, 'r') as f:
                lines = f.read().strip().splitlines()
                dataset_dir = val_path.parent
                for line in lines:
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
            logger.log(f"[SYSTEM] Successfully loaded random sample from official COCO val2017 ({len(all_imgs)} total images available)")
            return all_imgs[:MAX_IMAGES]
    except Exception as e:
        logger.log(f"[WARNING] COCO val2017 not available ({e}). Falling back to COCO128...")

    # Fallback to local COCO128
    if os.path.exists(COCO_DIR) and len(glob.glob(os.path.join(COCO_DIR, '*.jpg'))) > 10:
        all_imgs = sorted(glob.glob(os.path.join(COCO_DIR, '*.jpg')))
        np.random.seed(42)
        np.random.shuffle(all_imgs)
        return all_imgs[:MAX_IMAGES]
    
    logger.log("[SYSTEM] Downloading COCO128 dataset as fallback...")
    zip_url = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
    zip_path = "coco128.zip"
    try:
        urllib.request.urlretrieve(zip_url, zip_path)
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall('.')
        os.remove(zip_path)
        
        src_dir = os.path.join('coco128', 'images', 'train2017')
        if os.path.exists(src_dir):
            os.makedirs(COCO_DIR, exist_ok=True)
            for f in glob.glob(os.path.join(src_dir, '*.jpg')):
                os.rename(f, os.path.join(COCO_DIR, os.path.basename(f)))
        
        all_imgs = sorted(glob.glob(os.path.join(COCO_DIR, '*.jpg')))
        np.random.seed(42)
        np.random.shuffle(all_imgs)
        return all_imgs[:MAX_IMAGES]
    except Exception as e:
        logger.log(f"[ERROR] Failed to download COCO128: {e}")
        if not os.path.exists('test_image.jpg'):
            urllib.request.urlretrieve("https://ultralytics.com/images/bus.jpg", "test_image.jpg")
        return ['test_image.jpg']

images = setup_images()
logger.log(f"[SYSTEM] Loaded {len(images)} images for multi-image ablation")

# 2. Load model
logger.log("[SYSTEM] Booting YOLOv8n for Multi-Image Ablation Study...")
model = YOLO('yolov8n.pt')
LAYERS = [4, 6, 9]

# 3. Core functions
def apply_adaptive_sparsity(F_l, target_sparsity):
    abs_F_l = torch.abs(F_l)
    dynamic_tau = torch.quantile(abs_F_l.float(), target_sparsity).to(F_l.dtype)
    tau_min = torch.tensor(1e-4, dtype=F_l.dtype, device=F_l.device)
    tau_max = torch.tensor(0.07, dtype=F_l.dtype, device=F_l.device) 
    clamped_tau = torch.clamp(dynamic_tau, min=tau_min, max=tau_max)
    F_l_sparse = torch.where(abs_F_l < clamped_tau, torch.tensor(0.0, dtype=F_l.dtype, device=F_l.device), F_l)
    return F_l_sparse

def extract_sfp(model, input_tensor):
    tensors = {}
    hooks = []
    target_sparsities = {4: 0.10, 6: 0.07, 9: 0.05}
    for l in LAYERS:
        def make_hook(lid):
            def hook(module, inp, out):
                F_l = out.clone().detach()
                tensors[lid] = apply_adaptive_sparsity(F_l, target_sparsities[lid])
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

def run_with_tensors(model, tensors_dict, conf=0.25):
    hooks = []
    for lid, tensor in tensors_dict.items():
        h = model.model.model[lid].register_forward_hook(inject_hook(tensor))
        hooks.append(h)
    
    dummy = torch.zeros((1, 3, 640, 640))
    results = model(dummy, conf=conf, verbose=False)
    for h in hooks:
        h.remove()
    
    detections = []
    for box in results[0].boxes:
        detections.append({
            'class': model.names[int(box.cls)],
            'conf': float(box.conf),
        })
    return detections

# 4. Define ablation scenarios
SCENARIOS = {
    'All Layers (4,6,9)': LAYERS,
    'Without Layer 4': [6, 9],
    'Without Layer 6': [4, 9],
    'Without Layer 9': [4, 6],
}

# 5. Run multi-image ablation
logger.log_section(f"MULTI-IMAGE LAYER ABLATION STUDY (n={len(images)})")

# Data: scenario → list of per-image results
ablation_data = {name: [] for name in SCENARIOS}
class_losses = {name: {} for name in SCENARIOS}  # Track which classes are lost

for img_idx, img_path in enumerate(images):
    img_name = os.path.basename(img_path)
    
    try:
        img = cv2.imread(img_path)
        if img is None:
            continue
        
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (640, 640))
        inp = torch.from_numpy(img_resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        
        # Extract all 3 layers (clean baseline)
        sfp = extract_sfp(model, inp)
        
        # Get baseline detection count (full model)
        full_results = model(inp, conf=0.25, verbose=False)
        baseline_count = len(full_results[0].boxes)
        baseline_classes = set(model.names[int(b.cls)] for b in full_results[0].boxes)
        
        for scenario_name, active_layers in SCENARIOS.items():
            # Build tensor dict: active layers get real data, ablated layers get zeros
            tensors = {}
            for l in LAYERS:
                if l in active_layers:
                    tensors[l] = sfp[l]
                else:
                    tensors[l] = torch.zeros_like(sfp[l])
            
            detections = run_with_tensors(model, tensors)
            det_count = len(detections)
            det_classes = set(d['class'] for d in detections)
            avg_conf = sum(d['conf'] for d in detections) / max(det_count, 1) if det_count > 0 else 0
            
            preservation = det_count / max(baseline_count, 1) if baseline_count > 0 else (1.0 if det_count == 0 else 0.0)
            
            # Track which classes were lost
            lost_classes = baseline_classes - det_classes
            for cls_name in lost_classes:
                class_losses[scenario_name][cls_name] = class_losses[scenario_name].get(cls_name, 0) + 1
            
            ablation_data[scenario_name].append({
                'image': img_name,
                'baseline_count': baseline_count,
                'det_count': det_count,
                'avg_conf': avg_conf,
                'preservation': preservation,
                'lost_classes': list(lost_classes),
                'has_detections': det_count > 0,
            })
        
        # Progress bar
        all_layer_dets = ablation_data['All Layers (4,6,9)'][-1]['det_count']
        no_l4 = ablation_data['Without Layer 4'][-1]['det_count']
        no_l6 = ablation_data['Without Layer 6'][-1]['det_count']
        no_l9 = ablation_data['Without Layer 9'][-1]['det_count']
        logger.log(f"  [{img_idx+1:>2}/{len(images)}] {img_name:<25} "
              f"all={all_layer_dets:>2} | -L4={no_l4:>2} | -L6={no_l6:>2} | -L9={no_l9:>2}")
    
    except Exception as e:
        logger.log(f"  [{img_idx+1:>2}/{len(images)}] {img_name:<25} ERROR: {str(e)[:40]}")

# 6. AGGREGATE RESULTS
n = len(images)
logger.log_section(f"AGGREGATE ABLATION RESULTS (n={n})")

logger.log(f"\n{'Scenario':<25} | {'Mean Dets':>10} | {'Std':>7} | {'Mean Conf':>10} | "
      f"{'Preserve%':>10} | {'Any Dets':>10} | Status")
logger.log("─" * 95)

aggregate_results = {}

for scenario_name in SCENARIOS:
    data = ablation_data[scenario_name]
    if not data:
        continue
    
    det_counts = [d['det_count'] for d in data]
    confs = [d['avg_conf'] for d in data]
    preservations = [d['preservation'] for d in data]
    has_detections = [d['has_detections'] for d in data]
    
    mean_dets = sum(det_counts) / len(det_counts)
    std_dets = math.sqrt(sum((x - mean_dets)**2 for x in det_counts) / max(len(det_counts) - 1, 1))
    mean_conf = sum(confs) / len(confs) if any(c > 0 for c in confs) else 0
    mean_preserve = sum(preservations) / len(preservations) * 100
    std_preserve = math.sqrt(sum((p * 100 - mean_preserve)**2 for p in preservations) / max(len(preservations) - 1, 1))
    detect_rate = sum(has_detections) / len(has_detections) * 100
    
    if detect_rate < 50:
        status = "CRITICAL"
    elif detect_rate < 80:
        status = "DEGRADED"
    elif mean_preserve < 80:
        status = "PARTIAL"
    elif scenario_name == 'All Layers (4,6,9)':
        status = "BASELINE"
    else:
        status = "VIABLE"
    
    aggregate_results[scenario_name] = {
        'mean_dets': round(mean_dets, 2),
        'std_dets': round(std_dets, 2),
        'mean_conf': round(mean_conf, 4),
        'mean_preserve_pct': round(mean_preserve, 2),
        'std_preserve_pct': round(std_preserve, 2),
        'detect_rate_pct': round(detect_rate, 2),
        'status': status,
    }
    
    logger.log(f"{scenario_name:<25} | {mean_dets:>10.1f} | {std_dets:>6.1f} | {mean_conf:>10.3f} | "
          f"{mean_preserve:>9.1f}% | {detect_rate:>9.1f}% | {status}")

logger.log("─" * 95)

# 7. CLASS LOSS ANALYSIS
logger.log_section("CLASS LOSS ANALYSIS — Which Object Types Are Lost?")

class_loss_json = {}
for scenario_name in ['Without Layer 4', 'Without Layer 6', 'Without Layer 9']:
    losses = class_losses[scenario_name]
    if losses:
        sorted_losses = sorted(losses.items(), key=lambda x: x[1], reverse=True)
        logger.log(f"\n  {scenario_name}:")
        class_loss_json[scenario_name] = []
        for cls, count in sorted_losses:
            pct = count / n * 100
            logger.log(f"    -> '{cls}' lost in {count}/{n} images ({pct:.0f}%)")
            class_loss_json[scenario_name].append({'class': cls, 'lost_count': count, 'pct': round(pct, 1)})
    else:
        logger.log(f"\n  {scenario_name}: No object class losses detected")
        class_loss_json[scenario_name] = []

# 8. LAYER NECESSITY SCORE
logger.log_section(f"LAYER NECESSITY SCORES (n={n})")

layer_necessity = {}
baseline_dets = ablation_data['All Layers (4,6,9)']
for removed_layer in [4, 6, 9]:
    scenario = f'Without Layer {removed_layer}'
    ablated_dets = ablation_data[scenario]
    
    impacts = []
    for i in range(len(baseline_dets)):
        base = baseline_dets[i]['det_count']
        ablated = ablated_dets[i]['det_count']
        if base > 0:
            impact = (base - ablated) / base * 100
        else:
            impact = 0
        impacts.append(impact)
    
    mean_impact = sum(impacts) / len(impacts)
    images_with_loss = sum(1 for imp in impacts if imp > 0)
    images_total_failure = sum(1 for imp in impacts if imp >= 100)
    
    grade = 'MANDATORY' if images_with_loss > n * 0.5 else ('BENEFICIAL' if images_with_loss > 0 else 'OPTIONAL')
    
    layer_necessity[f"Layer_{removed_layer}"] = {
        'mean_detection_loss_pct': round(mean_impact, 2),
        'images_with_any_loss': images_with_loss,
        'images_with_total_failure': images_total_failure,
        'grade': grade,
    }
    
    logger.log(f"\n  Layer {removed_layer}:")
    logger.log(f"    -> Mean Detection Loss:     {mean_impact:.1f}%")
    logger.log(f"    -> Images With Any Loss:    {images_with_loss}/{n} ({images_with_loss/n*100:.0f}%)")
    logger.log(f"    -> Images With Total Death:  {images_total_failure}/{n} ({images_total_failure/n*100:.0f}%)")
    logger.log(f"    -> NECESSITY GRADE: {grade}")

# 9. KEY FINDING
logger.log_section("KEY FINDING FOR PAPER")
logger.log(f"  Previous n=1 result: All 3 layers mandatory; removing any = total system death")
logger.log(f"  Multi-image (n={n}) result:")

for removed_layer in [4, 6, 9]:
    ablated = ablation_data[f'Without Layer {removed_layer}']
    total_failures = sum(1 for d in ablated if not d['has_detections'])
    mean_preserve = sum(d['preservation'] for d in ablated) / len(ablated) * 100
    logger.log(f"    -L{removed_layer}: {total_failures}/{n} total failures, {mean_preserve:.0f}% mean preservation")

# 10. Save structured JSON results
logger.set_result("num_images", n)
logger.set_result("aggregate_scenarios", aggregate_results)
logger.set_result("class_loss_analysis", class_loss_json)
logger.set_result("layer_necessity_scores", layer_necessity)

logger.finalize()