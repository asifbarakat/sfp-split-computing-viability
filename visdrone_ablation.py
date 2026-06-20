import torch
import cv2
import os
import glob
import math
from ultralytics import YOLO
from output_logger import ResultLogger

# ============================================================================
# VISDRONE LAYER ABLATION STUDY — Surveillance Domain (n=20)
# ============================================================================
# Tests which SFP layers are critical for aerial surveillance detection.
# Hypothesis: Layer 4 (P3/8, high-resolution) should be even MORE critical
# on VisDrone than COCO because tiny drone objects live exclusively in P3.
# Protocol mirrors COCO ablation exactly for 1:1 comparison.
# ============================================================================

logger = ResultLogger("visdrone_ablation")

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
logger.log(f"[SYSTEM] Loaded {len(images)} VisDrone images for ablation study")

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
logger.log_section(f"VISDRONE LAYER ABLATION STUDY (n={len(images)})")

ablation_data = {name: [] for name in SCENARIOS}
class_losses = {name: {} for name in SCENARIOS}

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
        
        full_results = model(inp, conf=0.25, verbose=False)
        baseline_count = len(full_results[0].boxes)
        baseline_classes = set(model.names[int(b.cls)] for b in full_results[0].boxes)
        
        for scenario_name, active_layers in SCENARIOS.items():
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
        'detect_rate_pct': round(detect_rate, 2),
        'status': status,
    }
    
    logger.log(f"{scenario_name:<25} | {mean_dets:>10.1f} | {std_dets:>6.1f} | {mean_conf:>10.3f} | "
          f"{mean_preserve:>9.1f}% | {detect_rate:>9.1f}% | {status}")

logger.log("─" * 95)

# 7. CLASS LOSS ANALYSIS
logger.log_section("CLASS LOSS ANALYSIS — Which Surveillance Objects Are Lost?")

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

# 8. LAYER NECESSITY SCORES
logger.log_section(f"LAYER NECESSITY SCORES — VISDRONE (n={n})")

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

# 9. KEY FINDING — COCO vs VISDRONE COMPARISON
logger.log_section("KEY FINDING — COCO vs VISDRONE ABLATION COMPARISON")
logger.log(f"  COCO (n=20):")
logger.log(f"    -L4: 23.4% detection loss (Layer 4 = micro-object detail)")
logger.log(f"    -L6: 34.1% detection loss (Layer 6 = medium structure)")
logger.log(f"    -L9: 100% detection failure (Layer 9 = classification anchor)")
logger.log(f"\n  VISDRONE (n={n}):")
for removed_layer in [4, 6, 9]:
    ln = layer_necessity[f'Layer_{removed_layer}']
    logger.log(f"    -L{removed_layer}: {ln['mean_detection_loss_pct']:.1f}% detection loss ({ln['grade']})")

logger.log(f"\n  HYPOTHESIS CHECK:")
logger.log(f"    Layer 4 impact on VisDrone vs COCO: "
      f"{'CONFIRMED — tiny objects rely heavily on P3/8' if layer_necessity['Layer_4']['mean_detection_loss_pct'] > 23.4 else 'SURPRISING — similar impact'}")

# 10. Save structured JSON results
logger.set_result("dataset", "VisDrone-DET")
logger.set_result("num_images", n)
logger.set_result("aggregate_scenarios", aggregate_results)
logger.set_result("class_loss_analysis", class_loss_json)
logger.set_result("layer_necessity_scores", layer_necessity)

logger.finalize()
