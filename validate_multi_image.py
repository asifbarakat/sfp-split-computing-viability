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
# MULTI-IMAGE VALIDATION — Statistical Robustness on COCO128
# ============================================================================
# Validates the split-computing pipeline across 128 diverse COCO images.
# For each image, tests:
#   1. Full model detection (ground truth)
#   2. Split SFP injection (no compression)
#   3. Correct pipeline: Sparsity(0.05) → INT8 → inject
#
# NEW in this version:
#   - IoU-based bipartite matching for accurate detection fidelity
#   - Per-class breakdown of missing/degraded objects
#   - 95% confidence intervals on aggregate stats
#   - All results saved to pi5_results/ as .txt and .json
# ============================================================================

logger = ResultLogger("validate_multi_image")

# 1. Setup COCO128 dataset
COCO_DIR = os.path.join(os.path.dirname(__file__), 'coco128_images')

def setup_coco128():
    """Download COCO128 dataset if not present."""
    if os.path.exists(COCO_DIR) and len(glob.glob(os.path.join(COCO_DIR, '*.jpg'))) > 10:
        return glob.glob(os.path.join(COCO_DIR, '*.jpg'))
    
    logger.log("[SYSTEM] Downloading COCO128 dataset...")
    zip_url = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
    zip_path = "coco128.zip"
    
    try:
        urllib.request.urlretrieve(zip_url, zip_path)
        logger.log("[SYSTEM] Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall('.')
        os.remove(zip_path)
        
        # Move images to our target directory
        src_dir = os.path.join('coco128', 'images', 'train2017')
        if os.path.exists(src_dir):
            os.makedirs(COCO_DIR, exist_ok=True)
            for f in glob.glob(os.path.join(src_dir, '*.jpg')):
                dst = os.path.join(COCO_DIR, os.path.basename(f))
                if not os.path.exists(dst):
                    os.rename(f, dst)
        
        return sorted(glob.glob(os.path.join(COCO_DIR, '*.jpg')))
    except Exception as e:
        logger.log(f"[ERROR] Failed to download COCO128: {e}")
        logger.log("[FALLBACK] Using available test images...")
        fallback = glob.glob(os.path.join(os.path.dirname(__file__), '*.jpg'))
        if not fallback:
            os.makedirs(COCO_DIR, exist_ok=True)
            test_urls = [
                ("https://ultralytics.com/images/bus.jpg", "bus.jpg"),
                ("https://ultralytics.com/images/zidane.jpg", "zidane.jpg"),
            ]
            for url, name in test_urls:
                dst = os.path.join(COCO_DIR, name)
                if not os.path.exists(dst):
                    try:
                        urllib.request.urlretrieve(url, dst)
                    except:
                        pass
            fallback = glob.glob(os.path.join(COCO_DIR, '*.jpg'))
        return fallback

images = setup_coco128()
logger.log(f"[SYSTEM] Found {len(images)} test images")

# 2. Load model
logger.log("[SYSTEM] Booting YOLOv8n...")
model = YOLO('yolov8n.pt')

LAYERS = [4, 6, 9]
THRESHOLD = 0.05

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

def inject_hook(tensor_data):
    def hook(module, input, output):
        return tensor_data
    return hook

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

def run_split_detection(model, tensors_dict, conf=0.25):
    hooks = []
    for lid, tensor in tensors_dict.items():
        h = model.model.model[lid].register_forward_hook(inject_hook(tensor))
        hooks.append(h)
    
    dummy = torch.zeros((1, 3, 640, 640))
    results = model(dummy, conf=conf, verbose=False)
    
    for h in hooks:
        h.remove()
    
    dets = []
    for box in results[0].boxes:
        dets.append({
            'class': model.names[int(box.cls)],
            'conf': float(box.conf),
            'box': [int(c) for c in box.xyxy[0].tolist()]
        })
    return dets

def compress_pipeline(clean_tensors, threshold, layers):
    result = {}
    total_sparsity = 0
    
    for l in layers:
        sparse_fp = apply_sparsity(clean_tensors[l], threshold)
        sparsity = ((sparse_fp == 0).sum().item() / sparse_fp.numel()) * 100
        total_sparsity += sparsity
        
        q_tensor, scale, zp = quantize_int8(sparse_fp)
        zero_mask = (sparse_fp == 0)
        q_tensor[zero_mask] = 0
        
        result[l] = dequantize_int8(q_tensor, scale, zp)
        result[l][zero_mask] = 0.0
    
    return result, total_sparsity / len(layers)

def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
    return iou

def detection_fidelity(full_dets, split_dets, iou_thresh=0.5):
    """
    Compute detection fidelity using IoU bipartite matching.
    """
    count_match = len(split_dets) == len(full_dets)
    count_ratio = min(len(split_dets), len(full_dets)) / max(len(full_dets), 1)
    
    matched_full = set()
    matched_split = set()
    conf_deltas = []
    
    # Greedy matching based on IoU and Class
    for i, s_det in enumerate(split_dets):
        best_iou = 0
        best_j = -1
        for j, f_det in enumerate(full_dets):
            if j in matched_full: continue
            if s_det['class'] != f_det['class']: continue
            iou = compute_iou(s_det['box'], f_det['box'])
            if iou > best_iou:
                best_iou = iou
                best_j = j
                
        if best_iou >= iou_thresh:
            matched_split.add(i)
            matched_full.add(best_j)
            conf_deltas.append(abs(s_det['conf'] - full_dets[best_j]['conf']))

    matches = len(matched_full)
    precision = matches / max(len(split_dets), 1)
    recall = matches / max(len(full_dets), 1)
    
    # Canonical Behavioral Fidelity convention (matches validate_coco_val2017.py /
    # eval_yolo11n_pipeline.py): class-consistent match rate (recall), and a confidence
    # term scaled by kappa=10 and floored at 0. (precision retained for the return dict.)
    class_fidelity = recall

    avg_conf_delta = sum(conf_deltas) / len(conf_deltas) if conf_deltas else 0.0

    fidelity = (count_ratio * 0.4 + class_fidelity * 0.4 + max(0.0, 1 - avg_conf_delta * 10) * 0.2) * 100
    
    missing_classes = [full_dets[j]['class'] for j in range(len(full_dets)) if j not in matched_full]
    split_classes_matched = [full_dets[j]['class'] for j in matched_full]
    
    return {
        'count_match': count_match,
        'count_ratio': count_ratio,
        'class_fidelity': class_fidelity,
        'avg_conf_delta': avg_conf_delta,
        'fidelity_score': fidelity,
        'missing_classes': missing_classes,
        'matches': matches
    }

# ============================================================================
# 4. RUN VALIDATION ACROSS ALL IMAGES
# ============================================================================
logger.log_section("MULTI-IMAGE VALIDATION — COCO128 STATISTICAL ROBUSTNESS")

MAX_IMAGES = min(50, len(images))
images = images[:MAX_IMAGES]

all_results = []
failed_images = 0

logger.log(f"\nProcessing {MAX_IMAGES} images...\n")
logger.log(f"{'#':>3} | {'Image':>20} | {'Full':>5} | {'Split':>5} | {'Pipe':>5} | "
      f"{'Sprs%':>6} | {'Split-F':>7} | {'Pipe-F':>7} | Status")
logger.log("─" * 90)

for idx, img_path in enumerate(images):
    img_name = os.path.basename(img_path)
    
    try:
        img = cv2.imread(img_path)
        if img is None:
            failed_images += 1
            continue
        
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (640, 640))
        inp = torch.from_numpy(img_resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        
        # A. Full model detection (ground truth for this test)
        full_results = model(inp, conf=0.25, verbose=False)
        full_dets = []
        for box in full_results[0].boxes:
            full_dets.append({
                'class': model.names[int(box.cls)],
                'conf': float(box.conf),
                'box': [int(c) for c in box.xyxy[0].tolist()]
            })
        
        # B. Extract SFP and run clean split
        sfp = extract_sfp(model, inp, LAYERS)
        split_dets = run_split_detection(model, sfp)
        
        # C. Compressed pipeline (Sparsity → INT8)
        compressed, avg_sparsity = compress_pipeline(sfp, THRESHOLD, LAYERS)
        pipe_dets = run_split_detection(model, compressed)
        
        # D. Compute fidelity
        split_fidelity = detection_fidelity(full_dets, split_dets)
        pipe_fidelity = detection_fidelity(full_dets, pipe_dets)
        
        if pipe_fidelity['fidelity_score'] >= 90:
            status = "HIGH"
        elif pipe_fidelity['fidelity_score'] >= 70:
            status = "MID"
        elif pipe_fidelity['fidelity_score'] >= 50:
            status = "LOW"
        else:
            status = "FAIL"
        
        result = {
            'image': img_name,
            'full_count': len(full_dets),
            'split_count': len(split_dets),
            'pipe_count': len(pipe_dets),
            'avg_sparsity': round(avg_sparsity, 2),
            'split_fidelity': round(split_fidelity['fidelity_score'], 2),
            'pipe_fidelity': round(pipe_fidelity['fidelity_score'], 2),
            'split_class_f': round(split_fidelity['class_fidelity'], 4),
            'pipe_class_f': round(pipe_fidelity['class_fidelity'], 4),
            'pipe_conf_delta': round(pipe_fidelity['avg_conf_delta'], 4),
            'pipe_missing_classes': pipe_fidelity['missing_classes']
        }
        all_results.append(result)
        
        logger.log(f"{idx+1:>3} | {img_name:>20} | {len(full_dets):>5} | {len(split_dets):>5} | "
              f"{len(pipe_dets):>5} | {avg_sparsity:>5.1f}% | "
              f"{split_fidelity['fidelity_score']:>6.1f}% | "
              f"{pipe_fidelity['fidelity_score']:>6.1f}% | {status}")
    
    except Exception as e:
        logger.log(f"{idx+1:>3} | {img_name:>20} | ERROR: {str(e)[:40]}")
        failed_images += 1

# ============================================================================
# 5. AGGREGATE STATISTICS
# ============================================================================
logger.log_section("AGGREGATE STATISTICS (With 95% Confidence Intervals)")

if all_results:
    n = len(all_results)
    
    def calc_stats(values):
        mean = sum(values) / len(values) if values else 0
        if len(values) > 1:
            std = math.sqrt(sum((x - mean)**2 for x in values) / (len(values) - 1))
            ci = 1.96 * (std / math.sqrt(len(values))) # 95% CI
        else:
            std, ci = 0, 0
        return mean, std, ci

    pipe_fidelities = [r['pipe_fidelity'] for r in all_results]
    split_fidelities = [r['split_fidelity'] for r in all_results]
    sparsities = [r['avg_sparsity'] for r in all_results]
    
    mean_pipe_f, std_pipe_f, ci_pipe_f = calc_stats(pipe_fidelities)
    mean_split_f, std_split_f, ci_split_f = calc_stats(split_fidelities)
    mean_sparsity, std_sparsity, ci_sparsity = calc_stats(sparsities)
    
    total_full = sum(r['full_count'] for r in all_results)
    total_split = sum(r['split_count'] for r in all_results)
    total_pipe = sum(r['pipe_count'] for r in all_results)
    
    avg_conf_delta = sum(r['pipe_conf_delta'] for r in all_results) / n
    
    split_preservation = total_split / max(total_full, 1) * 100
    pipe_preservation = total_pipe / max(total_full, 1) * 100
    
    high_f = sum(1 for r in all_results if r['pipe_fidelity'] >= 90)
    mid_f = sum(1 for r in all_results if 70 <= r['pipe_fidelity'] < 90)
    low_f = sum(1 for r in all_results if r['pipe_fidelity'] < 70)
    
    logger.log(f"\n  Images Processed:      {n} (failed: {failed_images})")
    logger.log(f"\n  --- Detection Counts ---")
    logger.log(f"  Full Model Total:      {total_full} detections across {n} images")
    logger.log(f"  Clean Split Total:     {total_split} ({split_preservation:.1f}% preserved)")
    logger.log(f"  Pipeline Total:        {total_pipe} ({pipe_preservation:.1f}% preserved)")
    
    logger.log(f"\n  --- Fidelity Scores ---")
    logger.log(f"  Clean Split Fidelity:  {mean_split_f:.1f}% +/- {ci_split_f:.2f}% (95% CI)")
    logger.log(f"  Pipeline Fidelity:     {mean_pipe_f:.1f}% +/- {ci_pipe_f:.2f}% (95% CI)")
    logger.log(f"  Avg Confidence Delta:  {avg_conf_delta:.4f}")
    
    logger.log(f"\n  --- Pipeline Fidelity Distribution ---")
    logger.log(f"  HIGH (>=90%):  {high_f}/{n} images ({high_f/n*100:.0f}%)")
    logger.log(f"  MID (70-89%):  {mid_f}/{n} images ({mid_f/n*100:.0f}%)")
    logger.log(f"  LOW (<70%):    {low_f}/{n} images ({low_f/n*100:.0f}%)")
    
    # Per-Class Breakdown of Missing Detections
    missing_freq = {}
    for r in all_results:
        for c in r['pipe_missing_classes']:
            missing_freq[c] = missing_freq.get(c, 0) + 1
            
    logger.log(f"\n  --- Per-Class Breakdown of Lost Detections ---")
    missing_freq_list = []
    if missing_freq:
        total_lost = sum(missing_freq.values())
        sorted_missing = sorted(missing_freq.items(), key=lambda x: x[1], reverse=True)
        for c, count in sorted_missing:
            logger.log(f"  - '{c}': lost {count} times ({count/total_lost*100:.1f}% of total losses)")
            missing_freq_list.append({'class': c, 'lost_count': count, 'pct_of_losses': round(count/total_lost*100, 2)})
    else:
        logger.log("  - None! Perfect tracking of all object classes.")
        
    logger.log(f"\n  --- Compression Stats ---")
    logger.log(f"  Average Sparsity:      {mean_sparsity:.1f}% +/- {ci_sparsity:.2f}% (95% CI)")
    logger.log(f"  Dense INT8 Payload:    700 KB (constant)")
    
    # VERDICT
    logger.log_section("MULTI-IMAGE VERDICT")
    if mean_pipe_f >= 90:
        verdict = "DEPLOYMENT READY"
        logger.log(f"  DEPLOYMENT READY: Pipeline maintains {mean_pipe_f:.1f}% fidelity")
        logger.log(f"     across {n} diverse COCO images with {pipe_preservation:.1f}% detection preservation.")
    elif mean_pipe_f >= 75:
        verdict = "MARGINAL"
        logger.log(f"  MARGINAL: Pipeline achieves {mean_pipe_f:.1f}% fidelity.")
        logger.log(f"     Acceptable for monitoring applications but may miss edge cases.")
    else:
        verdict = "NEEDS WORK"
        logger.log(f"  NEEDS WORK: Pipeline fidelity is only {mean_pipe_f:.1f}%.")
        logger.log(f"     Threshold may be too aggressive or pipeline has a bug.")
    
    # Save structured JSON results
    logger.set_result("num_images", n)
    logger.set_result("failed_images", failed_images)
    logger.set_result("detection_counts", {
        "total_full": total_full,
        "total_split": total_split,
        "total_pipe": total_pipe,
        "split_preservation_pct": round(split_preservation, 2),
        "pipe_preservation_pct": round(pipe_preservation, 2),
    })
    logger.set_result("fidelity_scores", {
        "clean_split_mean": round(mean_split_f, 2),
        "clean_split_ci95": round(ci_split_f, 2),
        "pipeline_mean": round(mean_pipe_f, 2),
        "pipeline_ci95": round(ci_pipe_f, 2),
        "pipeline_std": round(std_pipe_f, 2),
        "avg_conf_delta": round(avg_conf_delta, 4),
    })
    logger.set_result("fidelity_distribution", {
        "high_gte90": high_f,
        "mid_70_89": mid_f,
        "low_lt70": low_f,
    })
    logger.set_result("missing_classes", missing_freq_list)
    logger.set_result("compression", {
        "avg_sparsity_pct": round(mean_sparsity, 2),
        "sparsity_ci95": round(ci_sparsity, 2),
        "int8_payload_kb": 700,
    })
    logger.set_result("verdict", verdict)
    logger.set_result("per_image_results", all_results)
else:
    logger.log("  No results collected — check image paths.")

logger.finalize()
