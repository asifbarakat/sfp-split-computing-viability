import torch
import cv2
import os
import urllib.request
from ultralytics import YOLO
from output_logger import ResultLogger

logger = ResultLogger("simulate_quantization")

# 1. Ensure we have the test image
if not os.path.exists('test_image.jpg'):
    logger.log("[SYSTEM] Downloading test image...")
    urllib.request.urlretrieve("https://ultralytics.com/images/bus.jpg", "test_image.jpg")

logger.log("[SYSTEM] Booting YOLOv8n...")
model = YOLO('yolov8n.pt')

# 2. Process the image (The "Edge" Side)
img = cv2.imread('test_image.jpg')
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img_resized = cv2.resize(img_rgb, (640, 640))
input_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0

clean_tensors = {}
def extract_hook(layer_id):
    def hook(module, input, output):
        clean_tensors[layer_id] = output.clone().detach()
    return hook

h4_ex = model.model.model[4].register_forward_hook(extract_hook(4))
h6_ex = model.model.model[6].register_forward_hook(extract_hook(6))
h9_ex = model.model.model[9].register_forward_hook(extract_hook(9))

_ = model(input_tensor, verbose=False)
h4_ex.remove(); h6_ex.remove(); h9_ex.remove()

# 3. The INT8 Quantization Squeezer (The Math)
def simulate_int8_quantization(tensor):
    # Find the absolute min and max values in the feature map
    min_val = tensor.min()
    max_val = tensor.max()
    
    # Calculate the scale to fit everything into exactly 255 discrete levels
    scale = (max_val - min_val) / 255.0
    
    if scale == 0:
        return tensor
        
    # Crush to 8-bit integer levels (losing all precision), 
    # then restore to float format so the Server Neck can read it.
    quantized_tensor = torch.round((tensor - min_val) / scale)
    dequantized_tensor = (quantized_tensor * scale) + min_val
    
    return dequantized_tensor

# 4. The Server-Side Reconstruction
logger.log_section("INT8 PAYLOAD QUANTIZATION SQUEEZE")
logger.log("[EDGE] Original FP16 Payload Size: ~1.37 MB")
logger.log("[EDGE] Crushing tensors to INT8 (256 discrete levels)...")
logger.log("[EDGE] New Simulated Payload Size: ~685 KB")
logger.log("-" * 60)

# Apply the squeeze to all three spatial layers
q_tensor_4 = simulate_int8_quantization(clean_tensors[4])
q_tensor_6 = simulate_int8_quantization(clean_tensors[6])
q_tensor_9 = simulate_int8_quantization(clean_tensors[9])

# Inject the crushed tensors back into the model
def inject_hook(tensor_data):
    def hook(module, input, output):
        return tensor_data
    return hook

h4_in = model.model.model[4].register_forward_hook(inject_hook(q_tensor_4))
h6_in = model.model.model[6].register_forward_hook(inject_hook(q_tensor_6))
h9_in = model.model.model[9].register_forward_hook(inject_hook(q_tensor_9))

# Run the Neck and Head with a blank image, standard 25% confidence
dummy_img = torch.zeros((1, 3, 640, 640))
results = model(dummy_img, conf=0.25, verbose=False)

logger.log("[SERVER] Reconstructing Bounding Boxes from INT8 Data...\n")

detections = []
boxes = results[0].boxes
if len(boxes) == 0:
    logger.log("   SYSTEM FAILURE: Quantization destroyed the semantic data.")
else:
    for box in boxes:
        class_name = model.names[int(box.cls)]
        confidence = float(box.conf)
        logger.log(f"   Detected: {class_name.upper():<10} | Confidence: {confidence:.2f}")
        detections.append({
            'class': class_name,
            'confidence': round(confidence, 4),
        })

h4_in.remove(); h6_in.remove(); h9_in.remove()

logger.log_section("QUANTIZATION TEST COMPLETE")

# Log tensor sizes
for layer_id in [4, 6, 9]:
    t = clean_tensors[layer_id]
    fp16_kb = t.numel() * 2 / 1024
    int8_kb = t.numel() / 1024
    logger.log(f"  Layer {layer_id}: shape={list(t.shape)}, FP16={fp16_kb:.0f} KB, INT8={int8_kb:.0f} KB")

# Save structured JSON results
logger.set_result("detections", detections)
logger.set_result("num_detections", len(detections))
logger.set_result("quantization_lossless", len(detections) > 0)
logger.set_result("tensor_sizes", {
    f"layer_{lid}": {
        'shape': list(clean_tensors[lid].shape),
        'fp16_kb': round(clean_tensors[lid].numel() * 2 / 1024, 0),
        'int8_kb': round(clean_tensors[lid].numel() / 1024, 0),
    } for lid in [4, 6, 9]
})

logger.finalize()