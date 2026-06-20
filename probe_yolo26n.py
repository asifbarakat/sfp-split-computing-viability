import torch
import cv2
import os
import time
import urllib.request
from ultralytics import YOLO

# ============================================================
# YOLO26n ARCHITECTURE PROBE & SPLIT COMPUTING FEASIBILITY TEST
# ============================================================
# YOLO26n — the LATEST Ultralytics model (Jan 2026)
# Key differences from YOLOv8n & YOLO11n:
#   - NMS-Free End-to-End inference (no post-processing overhead)
#   - DFL Removal (reg_max=1) — simpler bounding box regression
#   - C3k2 + C2PSA backbone (same as YOLO11n)
#   - Head C3k2 blocks use full kernels (True) vs YOLO11n (False)
#   - Dual-Head: one-to-one (default) + one-to-many
#   - 2.57M params, 6.1 GFLOPs — LIGHTEST in series
#   - Up to 43% faster CPU inference (claimed)
# ============================================================

# 1. Setup
if not os.path.exists('test_image.jpg'):
    print("[SYSTEM] Downloading test image...")
    urllib.request.urlretrieve("https://ultralytics.com/images/bus.jpg", "test_image.jpg")

print("[SYSTEM] Booting YOLO26n (Edge-First, NMS-Free Architecture)...")
model = YOLO('yolo26n.pt')

def count_parameters(model_params):
    return sum(p.numel() for p in model_params)

total_params = count_parameters(model.model.parameters())

# 2. PHASE 1: Architecture Reconnaissance
print("\n" + "="*75)
print("🔍 PHASE 1: YOLO26n INTERNAL ARCHITECTURE MAP")
print("="*75)

layer_shapes = {}

def get_shape_hook(layer_id):
    def hook(module, input, output):
        if isinstance(output, tuple):
            shape = output[0].shape
            size_kb = output[0].numel() * output[0].element_size() / 1024
        elif isinstance(output, list):
            shape = output[0].shape if len(output) > 0 else "list"
            size_kb = sum(t.numel() * t.element_size() for t in output if isinstance(t, torch.Tensor)) / 1024
        else:
            shape = output.shape
            size_kb = output.numel() * output.element_size() / 1024
        layer_shapes[layer_id] = shape
        print(f"   Layer [{layer_id:>2}] {module.__class__.__name__:<15} → Output: {str(list(shape)):<25} | Size: {size_kb:>8.1f} KB")
    return hook

hooks = []
for i, layer in enumerate(model.model.model):
    h = layer.register_forward_hook(get_shape_hook(i))
    hooks.append(h)

img = cv2.imread('test_image.jpg')
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img_resized = cv2.resize(img_rgb, (640, 640))
input_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0

# Use end2end=False to get standard YOLO output format for comparison
_ = model(input_tensor, verbose=False, end2end=False)

for h in hooks:
    h.remove()

print(f"\n📊 Total Parameters: {total_params / 1e6:.2f}M")
print(f"   (YOLOv8n: 3.20M | YOLO11n: 2.62M | YOLO26n: {total_params/1e6:.2f}M)")

# 3. PHASE 2: SFP Extraction at backbone output points
# From the YAML: head concat references layers 4, 6, and 10 (same as YOLO11n)
print("\n" + "="*75)
print("🧬 PHASE 2: SFP EXTRACTION & PAYLOAD ANALYSIS")
print("="*75)

clean_tensors = {}
def extract_hook(layer_id):
    def hook(module, input, output):
        clean_tensors[layer_id] = output.clone().detach()
    return hook

h4_ex = model.model.model[4].register_forward_hook(extract_hook(4))
h6_ex = model.model.model[6].register_forward_hook(extract_hook(6))
h10_ex = model.model.model[10].register_forward_hook(extract_hook(10))

_ = model(input_tensor, verbose=False, end2end=False)
h4_ex.remove(); h6_ex.remove(); h10_ex.remove()

print("\n[EDGE] Extracted Backbone Split Points:")
total_fp16_bytes = 0
total_int8_bytes = 0

for layer_id in [4, 6, 10]:
    t = clean_tensors[layer_id]
    fp16_bytes = t.numel() * 2
    int8_bytes = t.numel() * 1
    total_fp16_bytes += fp16_bytes
    total_int8_bytes += int8_bytes
    
    print(f"   Layer {layer_id:>2} | Shape: {str(list(t.shape)):<25} | "
          f"FP16: {fp16_bytes/1024:>7.1f} KB | INT8: {int8_bytes/1024:>7.1f} KB")

print("-" * 75)
print(f"   TOTAL MULTIPLEXED PAYLOAD:")
print(f"   → FP16: {total_fp16_bytes/1024:.1f} KB ({total_fp16_bytes/(1024*1024):.2f} MB)")
print(f"   → INT8: {total_int8_bytes/1024:.1f} KB ({total_int8_bytes/(1024*1024):.2f} MB)")

yolov8_fp16_kb = 1370
yolo11_fp16_kb = 2200
print(f"\n   📊 Comparison:")
print(f"      YOLOv8n FP16:  {yolov8_fp16_kb} KB")
print(f"      YOLO11n FP16:  {yolo11_fp16_kb} KB")
print(f"      YOLO26n FP16:  {total_fp16_bytes/1024:.0f} KB")

diff_v8 = ((total_fp16_bytes/1024) - yolov8_fp16_kb) / yolov8_fp16_kb * 100
if diff_v8 > 0:
    print(f"      ⚠️  vs YOLOv8n: {diff_v8:.1f}% LARGER")
else:
    print(f"      ✅ vs YOLOv8n: {abs(diff_v8):.1f}% SMALLER")

# 4. PHASE 3: Split Inference Test
print("\n" + "="*75)
print("⚡ PHASE 3: SPLIT INFERENCE (INJECT → NECK → HEAD)")
print("="*75)

def inject_hook(tensor_data):
    def hook(module, input, output):
        return tensor_data
    return hook

h4_in = model.model.model[4].register_forward_hook(inject_hook(clean_tensors[4]))
h6_in = model.model.model[6].register_forward_hook(inject_hook(clean_tensors[6]))
h10_in = model.model.model[10].register_forward_hook(inject_hook(clean_tensors[10]))

dummy_img = torch.zeros((1, 3, 640, 640))
# Use end2end=False for standard NMS-based output (comparable to YOLOv8n)
results = model(dummy_img, conf=0.25, verbose=False, end2end=False)

print("[SERVER] Bounding Box Reconstruction from YOLO26n Split Tensors:\n")
boxes = results[0].boxes
if len(boxes) == 0:
    print("   ❌ System Failure: Split inference produced zero detections.")
else:
    for box in boxes:
        class_name = model.names[int(box.cls)]
        confidence = float(box.conf)
        coords = [int(c) for c in box.xyxy[0].tolist()]
        print(f"   ✅ Detected: {class_name.upper():<10} | Confidence: {confidence:.2f} | Box: {coords}")

h4_in.remove(); h6_in.remove(); h10_in.remove()

# Also test with end2end=True (NMS-free, the native YOLO26 mode)
print("\n[SERVER] Now testing NMS-Free (end2end=True) mode:")
h4_e2e = model.model.model[4].register_forward_hook(inject_hook(clean_tensors[4]))
h6_e2e = model.model.model[6].register_forward_hook(inject_hook(clean_tensors[6]))
h10_e2e = model.model.model[10].register_forward_hook(inject_hook(clean_tensors[10]))

results_e2e = model(dummy_img, conf=0.25, verbose=False)
boxes_e2e = results_e2e[0].boxes
if len(boxes_e2e) == 0:
    print("   ❌ NMS-Free mode: No detections.")
else:
    for box in boxes_e2e:
        class_name = model.names[int(box.cls)]
        confidence = float(box.conf)
        print(f"   ✅ Detected: {class_name.upper():<10} | Confidence: {confidence:.2f}")

h4_e2e.remove(); h6_e2e.remove(); h10_e2e.remove()

# 5. PHASE 4: INT8 Quantization Resilience
print("\n" + "="*75)
print("🗜️ PHASE 4: INT8 QUANTIZATION RESILIENCE TEST")
print("="*75)

def simulate_int8_quantization(tensor):
    min_val = tensor.min()
    max_val = tensor.max()
    scale = (max_val - min_val) / 255.0
    if scale == 0:
        return tensor
    quantized = torch.round((tensor - min_val) / scale)
    dequantized = (quantized * scale) + min_val
    return dequantized

q_tensors = {}
for layer_id in [4, 6, 10]:
    q_tensors[layer_id] = simulate_int8_quantization(clean_tensors[layer_id])

h4_q = model.model.model[4].register_forward_hook(inject_hook(q_tensors[4]))
h6_q = model.model.model[6].register_forward_hook(inject_hook(q_tensors[6]))
h10_q = model.model.model[10].register_forward_hook(inject_hook(q_tensors[10]))

results_q = model(dummy_img, conf=0.25, verbose=False, end2end=False)

print("[SERVER] Reconstruction from INT8-Crushed YOLO26n Tensors:\n")
boxes_q = results_q[0].boxes
if len(boxes_q) == 0:
    print("   ❌ System Failure: INT8 quantization destroyed semantic data.")
else:
    for box in boxes_q:
        class_name = model.names[int(box.cls)]
        confidence = float(box.conf)
        print(f"   ✅ Detected: {class_name.upper():<10} | Confidence: {confidence:.2f}")

h4_q.remove(); h6_q.remove(); h10_q.remove()

# 6. PHASE 5: Latency Benchmark — All Three Models Head-to-Head
print("\n" + "="*75)
print("⏱️ PHASE 5: THREE-WAY LATENCY BENCHMARK (CPU)")
print("="*75)

# Load all models
print("   Loading all three models for fair comparison...")
model_v8 = YOLO('yolov8n.pt')
model_v11 = YOLO('yolo11n.pt')
model_v26 = model  # Already loaded

models_bench = {
    "YOLOv8n":  model_v8,
    "YOLO11n":  model_v11,
    "YOLO26n":  model_v26,
}

latencies = {}
for name, m in models_bench.items():
    # Warmup
    for _ in range(3):
        _ = m(input_tensor, verbose=False)
    
    # Timed runs
    times = []
    for _ in range(10):
        start = time.time()
        _ = m(input_tensor, verbose=False)
        times.append((time.time() - start) * 1000)
    
    avg = sum(times) / len(times)
    latencies[name] = avg
    fps = 1000 / avg
    print(f"   {name:<10} → {avg:>6.1f} ms ({fps:>5.1f} FPS)")

# 7. Final three-way comparison
print("\n" + "="*75)
print("📋 FINAL THREE-WAY COMPARATIVE SUMMARY")
print("="*75)
print(f"{'Metric':<30} | {'YOLOv8n':>12} | {'YOLO11n':>12} | {'YOLO26n':>12}")
print("-" * 75)
print(f"{'Parameters':<30} | {'3.20M':>12} | {'2.62M':>12} | {f'{total_params/1e6:.2f}M':>12}")
print(f"{'GFLOPs':<30} | {'8.2':>12} | {'6.6':>12} | {'6.1':>12}")
print(f"{'Backbone Layers':<30} | {'0-9 (10)':>12} | {'0-10 (11)':>12} | {'0-10 (11)':>12}")
print(f"{'Split Points':<30} | {'4, 6, 9':>12} | {'4, 6, 10':>12} | {'4, 6, 10':>12}")
print(f"{'NMS Required':<30} | {'Yes':>12} | {'Yes':>12} | {'No (E2E)':>12}")
print(f"{'Block Type':<30} | {'C2f':>12} | {'C3k2+C2PSA':>12} | {'C3k2+C2PSA':>12}")
print(f"{'FP16 Payload (KB)':<30} | {f'{yolov8_fp16_kb}':>12} | {f'{yolo11_fp16_kb}':>12} | {f'{total_fp16_bytes/1024:.0f}':>12}")
print(f"{'INT8 Payload (KB)':<30} | {f'{yolov8_fp16_kb//2}':>12} | {f'{yolo11_fp16_kb//2}':>12} | {f'{total_int8_bytes/1024:.0f}':>12}")
lat_v8 = latencies["YOLOv8n"]
lat_v11 = latencies["YOLO11n"]
lat_v26 = latencies["YOLO26n"]
print(f"{'CPU Latency (ms)':<30} | {lat_v8:>11.1f} | {lat_v11:>11.1f} | {lat_v26:>11.1f}")
print(f"{'CPU FPS':<30} | {1000/lat_v8:>11.1f} | {1000/lat_v11:>11.1f} | {1000/lat_v26:>11.1f}")
print(f"{'Split Detections':<30} | {'✅':>12} | {'✅':>12} | {'✅' if len(boxes) > 0 else '❌':>12}")
print(f"{'INT8 Survives':<30} | {'✅':>12} | {'✅':>12} | {'✅' if len(boxes_q) > 0 else '❌':>12}")
print(f"{'NMS-Free Split Works':<30} | {'N/A':>12} | {'N/A':>12} | {'✅' if len(boxes_e2e) > 0 else '❌':>12}")
print("="*75)

# Verdict
print("\n" + "="*75)
print("🏆 VERDICT FOR EDGE IoT SPLIT COMPUTING")
print("="*75)
v26_payload = total_fp16_bytes/1024
if v26_payload > yolov8_fp16_kb:
    print(f"   YOLO26n FP16 payload ({v26_payload:.0f} KB) is {((v26_payload - yolov8_fp16_kb)/yolov8_fp16_kb*100):.0f}% larger than YOLOv8n ({yolov8_fp16_kb} KB)")
    print(f"   On a <1 Mbps network, this adds ~{((v26_payload - yolov8_fp16_kb)*8/1000):.1f} seconds of extra transmission time.")
    print(f"   YOLOv8n remains the optimal choice for bandwidth-constrained Edge IoT.")
else:
    print(f"   YOLO26n FP16 payload ({v26_payload:.0f} KB) is SMALLER than YOLOv8n ({yolov8_fp16_kb} KB)!")
    print(f"   YOLO26n may be a viable replacement for the Edge IoT pipeline.")
print("="*75)
