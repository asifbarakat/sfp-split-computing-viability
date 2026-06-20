import socket
import struct
import pickle
import torch
import cv2
import os
import urllib.request
from ultralytics import YOLO

SERVER_IP = '127.0.0.1' 
PORT = 65432

# 1. Auto-Download a test image if it's missing!
if not os.path.exists('test_image.jpg'):
    print("[EDGE] test_image.jpg not found! Downloading a standard test image...")
    urllib.request.urlretrieve("https://ultralytics.com/images/bus.jpg", "test_image.jpg")

print("[EDGE] Booting YOLOv8n Backbone...")
model = YOLO('yolov8n.pt')

# 2. Load the real image and format it for PyTorch
print("[EDGE] Processing real image...")
img = cv2.imread('test_image.jpg')
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # Fixed the BGR to RGB bug!
img_resized = cv2.resize(img_rgb, (640, 640))
input_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0

# 3. Percentile-Based Adaptive Sparsity with Safety Clamps
def apply_adaptive_sparsity(F_l, target_sparsity):
    """
    Applies percentile-based adaptive sparsity with safety clamps.
    """
    abs_F_l = torch.abs(F_l)
    # Calculate the dynamic threshold tau_l using torch.quantile (fast on CPU)
    dynamic_tau = torch.quantile(abs_F_l.float(), target_sparsity).to(F_l.dtype)
    
    # Apply Safety Clamps (Nuance 4)
    # Prevent tau from dropping to 0 on blank frames, or exceeding the safe zone (0.07)
    tau_min = torch.tensor(1e-4, dtype=F_l.dtype, device=F_l.device)
    tau_max = torch.tensor(0.07, dtype=F_l.dtype, device=F_l.device) 
    clamped_tau = torch.clamp(dynamic_tau, min=tau_min, max=tau_max)
    
    # Apply the threshold mask
    F_l_sparse = torch.where(abs_F_l < clamped_tau, torch.tensor(0.0, dtype=F_l.dtype, device=F_l.device), F_l)
    return F_l_sparse

def quantize_int8(tensor):
    """Per-tensor min-max unsigned 8-bit (uint8) quantization to [0, 255].

    Matches the operator used throughout the simulation scripts
    (simulate_quantization.py / simulate_combined_pipeline.py). This is Stage 2 of
    the deployed pipeline: it is what reduces the 1.4 MB FP16 SFP to the 700 KB INT8
    payload reported in the paper. Returns (uint8 tensor, scale, min_val) as Python
    floats so the metadata pickles cleanly.
    """
    min_val = float(tensor.min())
    max_val = float(tensor.max())
    scale = (max_val - min_val) / 255.0
    if scale == 0:
        return tensor.to(torch.uint8), 1.0, min_val
    quantized = torch.round((tensor - min_val) / scale).clamp(0, 255).to(torch.uint8)
    return quantized, scale, min_val

tensor_payload = {}

def get_feature_hook(layer_id):
    target_sparsities = {4: 0.10, 6: 0.07, 9: 0.05}
    def hook(module, input, output):
        # Stage 1: activation sparsity thresholding on the float feature map.
        F_l = output.clone().detach().float()
        F_l_sparse = apply_adaptive_sparsity(F_l, target_sparsities[layer_id])
        # Stage 2: per-tensor min-max INT8 quantization (sparsity -> INT8, the
        # non-commutative ordering required to avoid the "Physics Trap"). Storing the
        # uint8 array (1 byte/element) instead of FP16 (2 bytes) halves the payload to
        # the ~700 KB transmitted on the wire.
        q, scale, min_val = quantize_int8(F_l_sparse)
        tensor_payload[layer_id] = (q, scale, min_val)
    return hook

h4 = model.model.model[4].register_forward_hook(get_feature_hook(4))
h6 = model.model.model[6].register_forward_hook(get_feature_hook(6))
h9 = model.model.model[9].register_forward_hook(get_feature_hook(9))

# 4. Push the image through the Backbone
_ = model(input_tensor, verbose=False)

h4.remove(); h6.remove(); h9.remove()

# 5. Package and Transmit
# Each layer entry is (uint8_tensor, scale, min_val); the server dequantizes before
# injection. This is the INT8 artifact the paper's payload/latency figures refer to.
print("[EDGE] Tensors extracted and quantized! Serializing INT8 payload...")
payload = (tensor_payload[4], tensor_payload[6], tensor_payload[9])
data_bytes = pickle.dumps(payload)
header = struct.pack('>I', len(data_bytes))

print(f"[EDGE] Connecting to Server at {SERVER_IP}:{PORT}...")
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.settimeout(10)  # 10 second connection timeout
    s.connect((SERVER_IP, PORT))
    s.sendall(header + data_bytes)
    print(f"[EDGE] SUCCESS! Transmitted {len(data_bytes) / 1024:.1f} KB INT8 image features.")