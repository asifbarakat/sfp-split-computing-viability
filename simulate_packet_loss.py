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
# MULTI-IMAGE PACKET LOSS ROBUSTNESS TEST — Statistical Robustness (n=100)
# ============================================================================
# Simulates network packet loss by randomly zeroing tensor elements at
# increasing rates [0%, 10%, 20%, 30%, 40%, 50%]. Tests across 100 COCO128
# images (seed=42) to find the generalized loss ceiling.
#
# Previous n=1 finding: System survives up to 40% packet loss
# This script validates whether that holds across diverse scenes.
# ============================================================================

logger = ResultLogger("simulate_packet_loss")

# 1. Setup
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
        if not os.path.exists('test_image.jpg'):
            urllib.request.urlretrieve("https://ultralytics.com/images/bus.jpg", "test_image.jpg")
        return ['test_image.jpg']

images = setup_images()
torch.manual_seed(42)
logger.log(f"[SYSTEM] Loaded {len(images)} images for multi-image packet loss test")

logger.log("[SYSTEM] Booting YOLOv8n for Multi-Image Packet Loss Robustness Test...")
model = YOLO('yolov8n.pt')
LAYERS = [4, 6, 9]

# 2. Core functions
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

def simulate_packet_loss(tensor, loss_rate):
    """Randomly zero out elements to simulate packet loss."""
    if loss_rate <= 0:
        return tensor.clone()
    mask = torch.rand_like(tensor.float()) > loss_rate
    return tensor * mask.to(tensor.dtype)

def run_detection(model, tensors_dict, conf=0.25):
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

# 3. Packet loss rates to test
LOSS_RATES = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50]
# Number of stochastic trials per image per loss rate (to reduce randomness noise)
NUM_TRIALS = 3

# 4. Run multi-image packet loss test
logger.log_section(f"MULTI-IMAGE PACKET LOSS ROBUSTNESS TEST (n={len(images)})")

loss_data = {rate: [] for rate in LOSS_RATES}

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
        
        # Get baseline
        full_results = model(inp, conf=0.25, verbose=False)
        baseline_count = len(full_results[0].boxes)
        baseline_classes = set(model.names[int(b.cls)] for b in full_results[0].boxes)
        
        for loss_rate in LOSS_RATES:
            # Average over multiple trials to reduce stochastic noise
            trial_dets = []
            trial_confs = []
            trial_classes_lost = []
            
            for trial in range(NUM_TRIALS):
                corrupted = {}
                for l in LAYERS:
                    corrupted[l] = simulate_packet_loss(sfp[l], loss_rate)
                
                detections = run_detection(model, corrupted)
                det_count = len(detections)
                avg_conf = sum(d['conf'] for d in detections) / max(det_count, 1) if det_count > 0 else 0
                det_classes = set(d['class'] for d in detections)
                classes_lost = baseline_classes - det_classes
                
                trial_dets.append(det_count)
                trial_confs.append(avg_conf)
                trial_classes_lost.append(len(classes_lost))
            
            avg_dets = sum(trial_dets) / NUM_TRIALS
            avg_conf = sum(trial_confs) / NUM_TRIALS
            avg_classes_lost = sum(trial_classes_lost) / NUM_TRIALS
            preservation = avg_dets / max(baseline_count, 1) if baseline_count > 0 else 1.0
            
            loss_data[loss_rate].append({
                'image': img_name,
                'baseline_count': baseline_count,
                'det_count': avg_dets,
                'avg_conf': avg_conf,
                'preservation': preservation,
                'classes_lost': avg_classes_lost,
                'has_detections': avg_dets > 0,
            })
        
        logger.log(f"  [{img_idx+1:>2}/{len(images)}] {img_name:<25} "
              f"0%={baseline_count:>2} | 20%={loss_data[0.20][-1]['det_count']:>4.1f} | "
              f"40%={loss_data[0.40][-1]['det_count']:>4.1f} | 50%={loss_data[0.50][-1]['det_count']:>4.1f}")
    
    except Exception as e:
        logger.log(f"  [{img_idx+1:>2}/{len(images)}] {img_name:<25} ERROR: {str(e)[:40]}")

# 5. AGGREGATE RESULTS
n = len(images)
logger.log_section(f"AGGREGATE PACKET LOSS RESULTS (n={n}, {NUM_TRIALS} trials/image/rate)")

logger.log(f"\n{'Loss Rate':>10} | {'Mean Dets':>10} | {'Std':>7} | {'Mean Conf':>10} | "
      f"{'Preserve%':>10} | {'Survival%':>10} | {'Cls Lost':>9} | Status")
logger.log("─" * 95)

aggregate_results = {}

for rate in LOSS_RATES:
    data = loss_data[rate]
    if not data:
        continue
    
    det_counts = [d['det_count'] for d in data]
    confs = [d['avg_conf'] for d in data]
    preservations = [d['preservation'] for d in data]
    survivors = [d['has_detections'] for d in data]
    cls_lost = [d['classes_lost'] for d in data]
    
    mean_dets = sum(det_counts) / len(det_counts)
    std_dets = math.sqrt(sum((x - mean_dets)**2 for x in det_counts) / max(len(det_counts) - 1, 1))
    mean_conf = sum(confs) / len(confs)
    mean_preserve = sum(preservations) / len(preservations) * 100
    std_preserve = math.sqrt(sum((p * 100 - mean_preserve)**2 for p in preservations) / max(len(preservations) - 1, 1))
    survival_rate = sum(survivors) / len(survivors) * 100
    mean_cls_lost = sum(cls_lost) / len(cls_lost)
    
    if survival_rate >= 95 and mean_preserve >= 80:
        status = "RESILIENT"
    elif survival_rate >= 80:
        status = "DEGRADED"
    elif survival_rate >= 50:
        status = "FRAGILE"
    else:
        status = "FAILURE"
    
    aggregate_results[f"{rate*100:.0f}%"] = {
        'mean_dets': round(mean_dets, 2),
        'std_dets': round(std_dets, 2),
        'mean_conf': round(mean_conf, 4),
        'mean_preserve_pct': round(mean_preserve, 2),
        'std_preserve_pct': round(std_preserve, 2),
        'survival_rate_pct': round(survival_rate, 2),
        'mean_classes_lost': round(mean_cls_lost, 2),
        'status': status,
    }
    
    logger.log(f"{rate*100:>9.0f}% | {mean_dets:>10.1f} | {std_dets:>6.1f} | {mean_conf:>10.3f} | "
          f"{mean_preserve:>9.1f}% | {survival_rate:>9.1f}% | {mean_cls_lost:>8.1f} | {status}")

logger.log("─" * 95)

# 6. FIND THE CEILING
logger.log_section(f"PACKET LOSS CEILING ANALYSIS (n={n})")

ceiling_info = None
for rate in LOSS_RATES:
    data = loss_data[rate]
    survival = sum(d['has_detections'] for d in data) / len(data) * 100
    preserve = sum(d['preservation'] for d in data) / len(data) * 100
    
    if survival < 80:
        logger.log(f"\n  CEILING REACHED AT {rate*100:.0f}% LOSS RATE")
        logger.log(f"     -> Only {survival:.0f}% of images retain any detections")
        logger.log(f"     -> Mean detection preservation: {preserve:.1f}%")
        
        # Show previous rate as the safe maximum
        safe_idx = LOSS_RATES.index(rate) - 1
        safe_rate_val = None
        if safe_idx >= 0:
            safe_rate = LOSS_RATES[safe_idx]
            safe_data = loss_data[safe_rate]
            safe_survival = sum(d['has_detections'] for d in safe_data) / len(safe_data) * 100
            logger.log(f"     -> Maximum safe loss rate: {safe_rate*100:.0f}% ({safe_survival:.0f}% survival)")
            safe_rate_val = safe_rate * 100
        
        ceiling_info = {
            "ceiling_rate_pct": rate * 100,
            "survival_at_ceiling": round(survival, 2),
            "preserve_at_ceiling": round(preserve, 2),
            "max_safe_rate_pct": safe_rate_val,
        }
        break
else:
    logger.log(f"\n  No ceiling reached — system survives up to {LOSS_RATES[-1]*100:.0f}% loss")
    ceiling_info = {"ceiling_rate_pct": None, "survives_all": True}

# 7. KEY FINDING
logger.log_section("KEY FINDING FOR PAPER")
logger.log(f"  Previous n=1 result: System survives up to 40% packet loss")

for rate in [0.20, 0.40]:
    data = loss_data[rate]
    survival = sum(d['has_detections'] for d in data) / len(data) * 100
    preserve = sum(d['preservation'] for d in data) / len(data) * 100
    logger.log(f"  Multi-image (n={n}) at {rate*100:.0f}%: {survival:.0f}% survival, {preserve:.0f}% preservation")

# 8. Save structured JSON results
logger.set_result("num_images", n)
logger.set_result("num_trials_per_rate", NUM_TRIALS)
logger.set_result("loss_rates_tested", [r * 100 for r in LOSS_RATES])
logger.set_result("aggregate_results", aggregate_results)
logger.set_result("ceiling_analysis", ceiling_info)

logger.finalize()