import torch
import cv2
import os
import time
import urllib.request
from ultralytics import YOLO

# ============================================================
# YOLO11n ARCHITECTURE PROBE & SPLIT COMPUTING FEASIBILITY TEST
# ============================================================
# YOLO11n key differences from YOLOv8n:
#   - C2f blocks replaced by C3k2 (smaller kernel CSP bottleneck)
#   - New C2PSA block (Cross-Stage Partial Self-Attention) at layer 10
#   - Backbone: 11 layers (0-10), Head starts at layer 11
#   - 2.6M params (vs YOLOv8n's 3.2M) — LIGHTER
#   - 6.6 GFLOPs (vs YOLOv8n's 8.2 GFLOPs) — FASTER
# ============================================================

# 1. Setup
if not os.path.exists('test_image.jpg'):
    print("[SYSTEM] Downloading test image...")
    urllib.request.urlretrieve("https://ultralytics.com/images/bus.jpg", "test_image.jpg")

print("[SYSTEM] Booting YOLO11n (C3k2 + C2PSA Architecture)...")
model = YOLO('yolo11n.pt')

# Count parameters — use ALL params, not just trainable (pretrained models freeze gradients)
def count_parameters(model_params):
    return sum(p.numel() for p in model_params)

total_params = count_parameters(model.model.parameters())

# 2. PHASE 1: Architecture Reconnaissance
# Map every single layer to understand the internal topology
print("\n" + "="*75)
print("🔍 PHASE 1: YOLO11n INTERNAL ARCHITECTURE MAP")
print("="*75)

layer_shapes = {}

def get_shape_hook(layer_id):
    def hook(module, input, output):
        if isinstance(output, tuple):
            shape = output[0].shape
        else:
            shape = output.shape
        layer_shapes[layer_id] = shape
        size_kb = output.numel() * output.element_size() / 1024 if not isinstance(output, tuple) else output[0].numel() * output[0].element_size() / 1024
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

_ = model(input_tensor, verbose=False)

for h in hooks:
    h.remove()

print(f"\n📊 Total Parameters: {total_params / 1e6:.2f}M")
print(f"   (YOLOv8n comparison: 3.20M — YOLO11n is {((3.2e6 - total_params) / 3.2e6 * 100):.1f}% lighter)")

# 3. PHASE 2: SFP Extraction at Candidate Split Points
# YOLO11n backbone has layers 0-10. The C3k2 outputs are at:
#   Layer 4: C3k2 [512, False, 0.25] — P3/8 equivalent
#   Layer 6: C3k2 [512, True]        — P4/16 equivalent  
#   Layer 8: C3k2 [1024, True]       — P5/32 equivalent
#   Layer 10: C2PSA [1024]           — NEW: Self-Attention enhanced P5
# The head concat references: layers 4, 6, and 10
print("\n" + "="*75)
print("🧬 PHASE 2: SFP EXTRACTION & PAYLOAD ANALYSIS")
print("="*75)

clean_tensors = {}
def extract_hook(layer_id):
    def hook(module, input, output):
        clean_tensors[layer_id] = output.clone().detach()
    return hook

# Extract at the three backbone output points that the Head actually references
# From the YAML: head concat uses layers 4, 6, and 10
h4_ex = model.model.model[4].register_forward_hook(extract_hook(4))
h6_ex = model.model.model[6].register_forward_hook(extract_hook(6))
h10_ex = model.model.model[10].register_forward_hook(extract_hook(10))

_ = model(input_tensor, verbose=False)
h4_ex.remove(); h6_ex.remove(); h10_ex.remove()

# Calculate payload sizes
print("\n[EDGE] Extracted Backbone Split Points:")
total_fp16_bytes = 0
total_int8_bytes = 0

for layer_id in [4, 6, 10]:
    t = clean_tensors[layer_id]
    fp16_bytes = t.numel() * 2  # FP16
    int8_bytes = t.numel() * 1  # INT8
    total_fp16_bytes += fp16_bytes
    total_int8_bytes += int8_bytes
    
    print(f"   Layer {layer_id:>2} | Shape: {str(list(t.shape)):<25} | "
          f"FP16: {fp16_bytes/1024:>7.1f} KB | INT8: {int8_bytes/1024:>7.1f} KB")

print("-" * 75)
print(f"   TOTAL MULTIPLEXED PAYLOAD:")
print(f"   → FP16: {total_fp16_bytes/1024:.1f} KB ({total_fp16_bytes/(1024*1024):.2f} MB)")
print(f"   → INT8: {total_int8_bytes/1024:.1f} KB ({total_int8_bytes/(1024*1024):.2f} MB)")

# YOLOv8n comparison
yolov8_fp16_kb = 1370  # ~1.37 MB
print(f"\n   📊 vs YOLOv8n FP16 Payload: {yolov8_fp16_kb:.0f} KB")
diff_pct = ((total_fp16_bytes/1024) - yolov8_fp16_kb) / yolov8_fp16_kb * 100
if diff_pct > 0:
    print(f"   ⚠️  YOLO11n payload is {diff_pct:.1f}% LARGER than YOLOv8n")
else:
    print(f"   ✅ YOLO11n payload is {abs(diff_pct):.1f}% SMALLER than YOLOv8n")

# 4. PHASE 3: Split Inference Test (Hook-Based Injection)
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
results = model(dummy_img, conf=0.25, verbose=False)

print("[SERVER] Bounding Box Reconstruction from YOLO11n Split Tensors:\n")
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

results_q = model(dummy_img, conf=0.25, verbose=False)

print("[SERVER] Reconstruction from INT8-Crushed YOLO11n Tensors:\n")
boxes_q = results_q[0].boxes
if len(boxes_q) == 0:
    print("   ❌ System Failure: INT8 quantization destroyed semantic data.")
else:
    for box in boxes_q:
        class_name = model.names[int(box.cls)]
        confidence = float(box.conf)
        print(f"   ✅ Detected: {class_name.upper():<10} | Confidence: {confidence:.2f}")

h4_q.remove(); h6_q.remove(); h10_q.remove()

# 6. PHASE 5: Latency Benchmark (Edge-Side Backbone Only)
print("\n" + "="*75)
print("⏱️ PHASE 5: EDGE-SIDE LATENCY BENCHMARK (CPU)")
print("="*75)

# Warmup
for _ in range(3):
    _ = model(input_tensor, verbose=False)

# Time full inference
times_full = []
for _ in range(10):
    start = time.time()
    _ = model(input_tensor, verbose=False)
    times_full.append((time.time() - start) * 1000)

avg_full = sum(times_full) / len(times_full)
print(f"   Full Inference (CPU):     {avg_full:.1f} ms ({1000/avg_full:.1f} FPS)")

# Compare with YOLOv8n
print("\n   Loading YOLOv8n for head-to-head comparison...")
model_v8 = YOLO('yolov8n.pt')

# Warmup
for _ in range(3):
    _ = model_v8(input_tensor, verbose=False)

times_v8 = []
for _ in range(10):
    start = time.time()
    _ = model_v8(input_tensor, verbose=False)
    times_v8.append((time.time() - start) * 1000)

avg_v8 = sum(times_v8) / len(times_v8)
print(f"   YOLOv8n Full Inference:   {avg_v8:.1f} ms ({1000/avg_v8:.1f} FPS)")
print(f"   YOLO11n Full Inference:   {avg_full:.1f} ms ({1000/avg_full:.1f} FPS)")

speedup = ((avg_v8 - avg_full) / avg_v8) * 100
if speedup > 0:
    print(f"\n   ✅ YOLO11n is {speedup:.1f}% FASTER than YOLOv8n")
else:
    print(f"\n   ⚠️  YOLO11n is {abs(speedup):.1f}% SLOWER than YOLOv8n")

# 7. Final Verdict
print("\n" + "="*75)
print("📋 FINAL COMPARATIVE SUMMARY")
print("="*75)
print(f"{'Metric':<30} | {'YOLOv8n':>15} | {'YOLO11n':>15}")
print("-" * 75)
print(f"{'Parameters':<30} | {'3.20M':>15} | {f'{total_params/1e6:.2f}M':>15}")
print(f"{'GFLOPs':<30} | {'8.2':>15} | {'6.6':>15}")
print(f"{'Backbone Layers':<30} | {'0-9 (10)':>15} | {'0-10 (11)':>15}")
print(f"{'Split Points':<30} | {'4, 6, 9':>15} | {'4, 6, 10':>15}")
print(f"{'Block Type':<30} | {'C2f':>15} | {'C3k2 + C2PSA':>15}")
print(f"{'FP16 Payload (KB)':<30} | {f'{yolov8_fp16_kb}':>15} | {f'{total_fp16_bytes/1024:.0f}':>15}")
print(f"{'INT8 Payload (KB)':<30} | {f'{yolov8_fp16_kb//2}':>15} | {f'{total_int8_bytes/1024:.0f}':>15}")
print(f"{'CPU Latency (ms)':<30} | {f'{avg_v8:.1f}':>15} | {f'{avg_full:.1f}':>15}")
print(f"{'Split Detections':<30} | {'✅ Working':>15} | {'✅' if len(boxes) > 0 else '❌':>15}")
print(f"{'INT8 Survives':<30} | {'✅ Working':>15} | {'✅' if len(boxes_q) > 0 else '❌':>15}")
print("="*75)
