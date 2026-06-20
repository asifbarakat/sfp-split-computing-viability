import torch
import torchvision
import cv2
import time
import os
import urllib.request
from ultralytics import YOLO
from output_logger import ResultLogger

logger = ResultLogger("benchmark_baselines")

# 1. Setup the image
if not os.path.exists('test_image.jpg'):
    logger.log("[SYSTEM] Downloading test image...")
    urllib.request.urlretrieve("https://ultralytics.com/images/bus.jpg", "test_image.jpg")

img = cv2.imread('test_image.jpg')
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Torchvision models expect float tensors scaled [0, 1]
img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
input_batch = img_tensor.unsqueeze(0)

logger.log_section("PHASE 1: Q1 JOURNAL NATIVE BASELINE BENCHMARK")

# 2. Load the Competitors
logger.log("[SYSTEM] Booting Heavyweight Cloud Baseline: Faster R-CNN (ResNet-50)...")
resnet_model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights='DEFAULT')
resnet_model.eval()

logger.log("[SYSTEM] Booting Lightweight Edge Baseline: SSD-MobileNetV3...")
mobilenet_model = torchvision.models.detection.ssdlite320_mobilenet_v3_large(weights='DEFAULT')
mobilenet_model.eval()

logger.log("[SYSTEM] Booting Your Architecture Baseline: YOLOv8n...")
yolo_model = YOLO('yolov8n.pt')

# Helper function to count parameters (Brain Size)
def get_param_count(model):
    """
    Safely extracts parameter counts from both raw PyTorch models 
    and Ultralytics wrapper objects.
    """
    if hasattr(model, 'model'):
        params = sum(p.numel() for p in model.model.parameters())
    else:
        params = sum(p.numel() for p in model.parameters())
    return params / 1e6  # Return in Millions

# 3. Benchmark ResNet-50 & MobileNetV3
models = {
    "Cloud Goliath: Faster R-CNN (ResNet-50)": resnet_model,
    "Edge Lightweight: SSD (MobileNetV3)": mobilenet_model
}

benchmark_results = {}

for name, model in models.items():
    logger.log(f"\n[BENCHMARKING] {name}")
    
    # Measure Size
    param_count = get_param_count(model)
    logger.log(f"   Brain Size:  {param_count:.2f} Million Parameters")
    
    # Warmup run (standard practice for accurate timing)
    with torch.no_grad():
        _ = model(input_batch)
    
    # Measure Latency
    start_time = time.time()
    with torch.no_grad():
        predictions = model(input_batch)
    end_time = time.time()
    
    inference_ms = (end_time - start_time) * 1000
    fps = 1000 / inference_ms
    logger.log(f"   CPU Latency: {inference_ms:.1f} ms ({fps:.1f} FPS)")
    
    # Measure Accuracy (>50% confidence)
    valid_detections = sum(1 for score in predictions[0]['scores'] if score > 0.5)
    logger.log(f"   Detections:  Found {valid_detections} objects with >50% confidence")
    
    benchmark_results[name] = {
        'params_M': round(param_count, 2),
        'inference_ms': round(inference_ms, 1),
        'fps': round(fps, 1),
        'detections_gt50': valid_detections,
    }

# 4. Benchmark YOLOv8n
logger.log(f"\n[BENCHMARKING] Your Champion: YOLOv8n (Native)")
yolo_params = get_param_count(yolo_model)
logger.log(f"   Brain Size:  {yolo_params:.2f} Million Parameters")

# Warmup
_ = yolo_model(img_rgb, verbose=False)

# Measure Latency
start_time = time.time()
yolo_preds = yolo_model(img_rgb, verbose=False)
end_time = time.time()

inference_ms = (end_time - start_time) * 1000
fps = 1000 / inference_ms
logger.log(f"   CPU Latency: {inference_ms:.1f} ms ({fps:.1f} FPS)")

# Measure Accuracy
boxes = yolo_preds[0].boxes
valid_detections = sum(1 for conf in boxes.conf if conf > 0.5)
logger.log(f"   Detections:  Found {valid_detections} objects with >50% confidence")

benchmark_results["YOLOv8n (Champion)"] = {
    'params_M': round(yolo_params, 2),
    'inference_ms': round(inference_ms, 1),
    'fps': round(fps, 1),
    'detections_gt50': int(valid_detections),
}

logger.log_section("BENCHMARK COMPLETE")

# Save structured JSON results
logger.set_result("benchmark_results", benchmark_results)

logger.finalize()