import socket
import struct
import pickle
import torch
from ultralytics import YOLO

HOST = '0.0.0.0'
PORT = 65432

print("[SERVER] Booting Server-Side YOLOv8n Model...")
model = YOLO('yolov8n.pt')

# This is the magic hack. It overwrites the server's internal layers with our Wi-Fi data.
# The edge sends each layer as (uint8_tensor, scale, min_val); we dequantize back to
# float32 here (the server has the compute budget) before injecting into the backbone.
def dequantize_int8(q, scale, min_val):
    return (q.float() * scale) + min_val

def inject_tensor(edge_entry):
    q, scale, min_val = edge_entry
    edge_tensor = dequantize_int8(q, scale, min_val)
    def hook(module, input, output):
        return edge_tensor.to(output.device).float()
    return hook

with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.bind((HOST, PORT))
    s.listen()
    print("[SERVER] Listening for Edge Node connection on port 65432...")
    
    conn, addr = s.accept()
    with conn:
        print(f"[SERVER] Edge Node connected from {addr}")
        
        while True:
            # 1. Read header and payload
            raw_msglen = conn.recv(4)
            if not raw_msglen:
                break
            msglen = struct.unpack('>I', raw_msglen)[0]
            
            data = bytearray()
            while len(data) < msglen:
                packet = conn.recv(4096)
                if not packet:
                    break
                data.extend(packet)
            
            # 2. Unpack the Edge Tensors
            edge_tensors = pickle.loads(data)
            t4, t6, t9 = edge_tensors
            print(f"[SERVER] Downloaded {len(data) / (1024*1024):.2f} MB Edge Payload")
            
            # 3. Attach injection hooks to overwrite the server's backbone
            h4 = model.model.model[4].register_forward_hook(inject_tensor(t4))
            h6 = model.model.model[6].register_forward_hook(inject_tensor(t6))
            h9 = model.model.model[9].register_forward_hook(inject_tensor(t9))
            
            # 4. Trigger the network with a blank image
            print("[SERVER] Injecting Edge data into the Neck and Head...")
            dummy_img = torch.zeros((1, 3, 640, 640))
            results = model(dummy_img, verbose=False)
            
            # 5. PRINT THE ACTUAL DETECTIONS
            print("\n" + "="*50)
            print("📊 YOLOv8 DETECTIONS (FROM MULTIPLEXED TENSORS)")
            print("="*50)
            
            boxes = results[0].boxes
            if len(boxes) == 0:
                print("No objects detected. (Confidence threshold might be too high)")
            else:
                for box in boxes:
                    class_name = model.names[int(box.cls)]
                    confidence = float(box.conf)
                    # Get the x, y coordinates of the bounding box
                    coords = [int(c) for c in box.xyxy[0].tolist()]
                    print(f"Detected: {class_name.upper():<10} | Confidence: {confidence:.2f} | Box: {coords}")
            print("="*50)
            
            # Cleanup hooks
            h4.remove(); h6.remove(); h9.remove()
            break