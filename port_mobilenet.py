import torch
import torchvision
import cv2
import os
import urllib.request

# 1. Setup
if not os.path.exists('test_image.jpg'):
    print("[SYSTEM] Downloading test image...")
    urllib.request.urlretrieve("https://ultralytics.com/images/bus.jpg", "test_image.jpg")

img = cv2.imread('test_image.jpg')
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
input_batch = img_tensor.unsqueeze(0)

print("[SYSTEM] Booting MobileNetV3 for Multiplex Port...")
model = torchvision.models.detection.ssdlite320_mobilenet_v3_large(weights='DEFAULT')
model.eval()

# 2. Extract the features
clean_tensors = {}
def extract_hook(block_id):
    def hook(module, input, output):
        clean_tensors[block_id] = output.clone().detach()
    return hook

h0_ex = model.backbone.features[0].register_forward_hook(extract_hook(0))
h1_ex = model.backbone.features[1].register_forward_hook(extract_hook(1))

with torch.no_grad():
    _ = model(input_batch)

h0_ex.remove(); h1_ex.remove()

# 3. Analyze the Payload
print("\n" + "="*65)
print("🧬 INITIATING ARCHITECTURE PORT (MOBILENET MULTIPLEXING)")
print("="*65)

# Calculate FP16 size (2 bytes per element)
size_40x40_bytes = clean_tensors[0].numel() * 2 
size_20x20_bytes = clean_tensors[1].numel() * 2 
total_kb = (size_40x40_bytes + size_20x20_bytes) / 1024

print(f"[EDGE] Intercepted 40x40 Feature Map: ~{size_40x40_bytes/1024:.1f} KB")
print(f"[EDGE] Intercepted 20x20 Feature Map: ~{size_20x20_bytes/1024:.1f} KB")
print("-" * 65)
print(f"[EDGE] Total Multiplexed Payload: ~{total_kb:.1f} KB (FP16)")
print("-" * 65)

# 4. Inject and Reconstruct (The "Server" Side)
def inject_hook(tensor_data):
    def hook(module, input, output):
        return tensor_data
    return hook

h0_in = model.backbone.features[0].register_forward_hook(inject_hook(clean_tensors[0]))
h1_in = model.backbone.features[1].register_forward_hook(inject_hook(clean_tensors[1]))

print("[SERVER] Reconstructing Bounding Boxes from Intercepted Data...\n")
dummy_input = torch.zeros((1, 3, 640, 640))

with torch.no_grad():
    predictions = model(dummy_input)

scores = predictions[0]['scores']
labels = predictions[0]['labels']

valid = 0
for i in range(len(scores)):
    if scores[i] > 0.5:
        valid += 1
        print(f"   ✅ Detected Object (Class {int(labels[i])}) | Confidence: {float(scores[i]):.2f}")

if valid == 0:
    print("   ❌ System Failure.")

h0_in.remove(); h1_in.remove()
print("="*65)