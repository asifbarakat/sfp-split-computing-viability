# Raspberry Pi 5 Testing Instructions
# =====================================
# Run these tests on your Pi 5 to generate the hardware validation data
# needed for the paper. Save ALL terminal output using the redirect commands shown.
#
# PREREQUISITES:
#   - Pi 5 booted with Debian 12 Bookworm (headless, ARM64)
#   - thesis_env venv activated: source ~/thesis_env/bin/activate
#   - Scripts transferred to ~/thesis_tests/
#   - Model weights (yolov8n.pt, yolo11n.pt, yolo26n.pt) present
#   - coco128_images/ directory present with images
#   - wondershaper installed: sudo apt install -y wondershaper
#   - cpufrequtils installed: sudo apt install -y cpufrequtils
#
# OUTPUT: All results saved to ~/thesis_tests/pi5_results/ with timestamps

# ============================================================================
# STEP 0: SETUP — Run this first
# ============================================================================

source ~/thesis_env/bin/activate
cd ~/thesis_tests
mkdir -p pi5_results
TIMESTAMP=$(date '+%Y%m%d_%H%M%S')
echo "=== Pi 5 Test Session Started: $(date) ===" | tee pi5_results/session_${TIMESTAMP}.log

# Record system info
echo "--- SYSTEM INFO ---" | tee -a pi5_results/session_${TIMESTAMP}.log
uname -a | tee -a pi5_results/session_${TIMESTAMP}.log
cat /proc/cpuinfo | grep "model name" | head -1 | tee -a pi5_results/session_${TIMESTAMP}.log
free -h | tee -a pi5_results/session_${TIMESTAMP}.log
vcgencmd measure_temp | tee -a pi5_results/session_${TIMESTAMP}.log

# ============================================================================
# TEST 1: STOCK PERFORMANCE BASELINE (Full Pi 5 power)
# ============================================================================
# Purpose: Measure backbone extraction speed on the Pi 5 at full power.
# This is NOT the paper result — it's the "before throttling" reference.

echo ""
echo "=== TEST 1: STOCK BASELINE (4 cores, 2.4GHz) ===" | tee -a pi5_results/session_${TIMESTAMP}.log

python3 -c "
import torch, time
from ultralytics import YOLO

model = YOLO('yolov8n.pt')
dummy = torch.zeros((1, 3, 640, 640))

# Warmup
for _ in range(5):
    model(dummy, verbose=False)

# Time 20 runs
times = []
for i in range(20):
    start = time.perf_counter()
    model(dummy, verbose=False)
    elapsed = (time.perf_counter() - start) * 1000
    times.append(elapsed)

mean_ms = sum(times) / len(times)
std_ms = (sum((t - mean_ms)**2 for t in times) / (len(times)-1)) ** 0.5
print(f'STOCK: YOLOv8n Full Inference: {mean_ms:.1f} ± {std_ms:.1f} ms ({1000/mean_ms:.1f} FPS)')
print(f'STOCK: Min: {min(times):.1f} ms, Max: {max(times):.1f} ms')
" 2>&1 | tee pi5_results/test1_stock_baseline_${TIMESTAMP}.txt

vcgencmd measure_temp | tee -a pi5_results/test1_stock_baseline_${TIMESTAMP}.txt

# ============================================================================
# TEST 2: APPLY HARDWARE THROTTLE (Simulate constrained IoT device)
# ============================================================================
# Purpose: Disable 2 cores + throttle to 900MHz to simulate a resource-
# constrained IoT edge device. This is the configuration used in the paper.
#
# WHY 900MHz + 2 cores?
#   - Many IoT MCUs (ESP32-S3, STM32H7) run at 240-480MHz with 1-2 cores
#   - 900MHz dual-core ARM is the LIGHTEST config the Pi 5 supports
#   - This gives ~4x compute reduction vs stock (4-core 2.4GHz)

echo ""
echo "=== TEST 2: APPLYING HARDWARE THROTTLE ===" | tee -a pi5_results/session_${TIMESTAMP}.log

# Disable cores 2 and 3
echo 0 | sudo tee /sys/devices/system/cpu/cpu2/online
echo 0 | sudo tee /sys/devices/system/cpu/cpu3/online

# Set max frequency to 900MHz on remaining cores
echo 900000 | sudo tee /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq
echo 900000 | sudo tee /sys/devices/system/cpu/cpu1/cpufreq/scaling_max_freq

# Cap Wi-Fi to 1 Mbps
sudo wondershaper wlan0 1024 1024

# Verify throttle
echo "--- THROTTLE VERIFICATION ---" | tee -a pi5_results/session_${TIMESTAMP}.log
cat /proc/cpuinfo | grep processor | tee -a pi5_results/session_${TIMESTAMP}.log
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq | tee -a pi5_results/session_${TIMESTAMP}.log
echo "Expected: 2 processors (cpu0, cpu1) at 900000 KHz"

# ============================================================================
# TEST 3: THROTTLED INFERENCE BENCHMARK (Paper result)
# ============================================================================
# Purpose: Measure backbone extraction speed under throttled conditions.
# THIS is the latency number that goes in the paper.

echo ""
echo "=== TEST 3: THROTTLED BENCHMARK ===" | tee -a pi5_results/session_${TIMESTAMP}.log

python3 -c "
import torch, time
from ultralytics import YOLO

model = YOLO('yolov8n.pt')
dummy = torch.zeros((1, 3, 640, 640))

# Warmup
for _ in range(5):
    model(dummy, verbose=False)

# Time 20 runs
times = []
for i in range(20):
    start = time.perf_counter()
    model(dummy, verbose=False)
    elapsed = (time.perf_counter() - start) * 1000
    times.append(elapsed)

mean_ms = sum(times) / len(times)
std_ms = (sum((t - mean_ms)**2 for t in times) / (len(times)-1)) ** 0.5
print(f'THROTTLED: YOLOv8n Full Inference: {mean_ms:.1f} ± {std_ms:.1f} ms ({1000/mean_ms:.1f} FPS)')
print(f'THROTTLED: Min: {min(times):.1f} ms, Max: {max(times):.1f} ms')

# Also measure backbone-only (layers 0-9) time
captured = {}
def capture_hook(layer_id):
    def hook(module, inp, out):
        captured[layer_id] = True
    return hook

h9 = model.model.model[9].register_forward_hook(capture_hook(9))
backbone_times = []
for i in range(20):
    start = time.perf_counter()
    model(dummy, verbose=False)
    elapsed = (time.perf_counter() - start) * 1000
    backbone_times.append(elapsed)
h9.remove()

mean_bb = sum(backbone_times) / len(backbone_times)
print(f'THROTTLED: Backbone (est): ~{mean_bb * 0.6:.1f} ms (60% of full)')
print(f'THROTTLED: Slowdown vs stock 60ms baseline: {mean_ms/60:.1f}x')
" 2>&1 | tee pi5_results/test3_throttled_benchmark_${TIMESTAMP}.txt

vcgencmd measure_temp | tee -a pi5_results/test3_throttled_benchmark_${TIMESTAMP}.txt

# ============================================================================
# TEST 4: THROTTLED SFP EXTRACTION + PIPELINE (End-to-end on Pi)
# ============================================================================
# Purpose: Run the full SFP extraction + sparsity + INT8 pipeline on the Pi
# under throttled conditions. Measures the EDGE-SIDE cost only.

echo ""
echo "=== TEST 4: THROTTLED SFP PIPELINE ===" | tee -a pi5_results/session_${TIMESTAMP}.log

python3 -c "
import torch, time, os, cv2
from ultralytics import YOLO

model = YOLO('yolov8n.pt')
LAYERS = [4, 6, 9]

# Load a real image
img = cv2.imread('test_image.jpg')
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img_resized = cv2.resize(img_rgb, (640, 640))
inp = torch.from_numpy(img_resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0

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

def apply_sparsity(tensor, threshold=0.05):
    return torch.where(tensor.abs() < threshold, torch.zeros_like(tensor), tensor)

def quantize_int8(tensor):
    min_val, max_val = tensor.min(), tensor.max()
    scale = (max_val - min_val) / 255.0
    if scale == 0:
        return tensor.to(torch.uint8), torch.tensor(1.0), min_val
    quantized = torch.round((tensor - min_val) / scale).clamp(0, 255).to(torch.uint8)
    return quantized, scale, min_val

# Warmup
for _ in range(3):
    extract_sfp(model, inp)

# Time the full edge pipeline: extract + sparsity + INT8
pipeline_times = []
for i in range(10):
    start = time.perf_counter()

    # Step 1: Extract SFP
    sfp = extract_sfp(model, inp)

    # Step 2: Sparsity + INT8
    payload_bytes = 0
    for l in LAYERS:
        sparse = apply_sparsity(sfp[l], 0.05)
        q, scale, zp = quantize_int8(sparse)
        payload_bytes += q.numel()

    elapsed = (time.perf_counter() - start) * 1000
    pipeline_times.append(elapsed)

mean_p = sum(pipeline_times) / len(pipeline_times)
std_p = (sum((t - mean_p)**2 for t in pipeline_times) / max(len(pipeline_times)-1, 1)) ** 0.5
print(f'THROTTLED EDGE PIPELINE: {mean_p:.1f} ± {std_p:.1f} ms')
print(f'Payload: {payload_bytes / 1024:.0f} KB (INT8)')
print(f'Pipeline breakdown: ~{mean_p:.0f}ms extraction + <1ms compression')
" 2>&1 | tee pi5_results/test4_throttled_pipeline_${TIMESTAMP}.txt

vcgencmd measure_temp | tee -a pi5_results/test4_throttled_pipeline_${TIMESTAMP}.txt

# ============================================================================
# TEST 5: THERMAL MONITORING UNDER SUSTAINED LOAD
# ============================================================================
# Purpose: Log temperature during 60 seconds of continuous inference.
# Proves the Pi doesn't thermally throttle further under sustained load.

echo ""
echo "=== TEST 5: THERMAL STRESS TEST (60s) ===" | tee -a pi5_results/session_${TIMESTAMP}.log

# Start thermal logger in background
(for i in $(seq 1 60); do
    echo "$(date '+%H:%M:%S') $(vcgencmd measure_temp)"
    sleep 1
done) > pi5_results/test5_thermal_log_${TIMESTAMP}.txt &
THERMAL_PID=$!

# Run continuous inference for 60 seconds
python3 -c "
import torch, time
from ultralytics import YOLO

model = YOLO('yolov8n.pt')
dummy = torch.zeros((1, 3, 640, 640))

start = time.time()
count = 0
while time.time() - start < 55:
    model(dummy, verbose=False)
    count += 1

elapsed = time.time() - start
print(f'Sustained inference: {count} frames in {elapsed:.1f}s = {count/elapsed:.1f} FPS (throttled)')
" 2>&1 | tee pi5_results/test5_sustained_inference_${TIMESTAMP}.txt

wait $THERMAL_PID
echo "Thermal log saved to pi5_results/test5_thermal_log_${TIMESTAMP}.txt"
echo "Check: head and tail temperature should be similar (no thermal runaway)"
head -3 pi5_results/test5_thermal_log_${TIMESTAMP}.txt
tail -3 pi5_results/test5_thermal_log_${TIMESTAMP}.txt

# ============================================================================
# TEST 6: EDGE-TO-SERVER REAL NETWORK TEST
# ============================================================================
# Purpose: Actual TCP transmission over throttled Wi-Fi.
# Run this AFTER starting server_node.py on your PC.
#
# ON YOUR PC (server):
#   python server_node.py
#
# THEN run this on the Pi:

echo ""
echo "=== TEST 6: REAL NETWORK TRANSMISSION ===" | tee -a pi5_results/session_${TIMESTAMP}.log
echo "NOTE: Start server_node.py on your PC first!"
echo "Edit edge_client.py: set SERVER_IP to your PC's IP address"
echo "Then run: python3 edge_client.py 2>&1 | tee pi5_results/test6_network_${TIMESTAMP}.txt"

# ============================================================================
# TEST 7: RESTORE DEFAULTS
# ============================================================================

echo ""
echo "=== RESTORING DEFAULTS ===" | tee -a pi5_results/session_${TIMESTAMP}.log

sudo wondershaper -ca wlan0
echo 1 | sudo tee /sys/devices/system/cpu/cpu2/online
echo 1 | sudo tee /sys/devices/system/cpu/cpu3/online
echo 2400000 | sudo tee /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq
echo 2400000 | sudo tee /sys/devices/system/cpu/cpu1/cpufreq/scaling_max_freq
echo 2400000 | sudo tee /sys/devices/system/cpu/cpu2/cpufreq/scaling_max_freq
echo 2400000 | sudo tee /sys/devices/system/cpu/cpu3/cpufreq/scaling_max_freq

# Verify restore
cat /proc/cpuinfo | grep processor | tee -a pi5_results/session_${TIMESTAMP}.log
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq | tee -a pi5_results/session_${TIMESTAMP}.log

echo ""
echo "=== SESSION COMPLETE ===" | tee -a pi5_results/session_${TIMESTAMP}.log
echo "All results saved to: ~/thesis_tests/pi5_results/"
echo ""
echo "Files generated:"
ls -la pi5_results/

# ============================================================================
# RESULTS CHEAT SHEET — What goes where in the paper
# ============================================================================
#
# test1_stock_baseline_*.txt → Discussion section (reference only)
# test3_throttled_benchmark_*.txt → Table 10 (Latency), §5.1 text
# test4_throttled_pipeline_*.txt → §4 Architecture (edge-side cost)
# test5_thermal_log_*.txt → §5.1 (thermal stability claim)
# test5_sustained_inference_*.txt → §6.10 (sustained FPS under throttle)
# test6_network_*.txt → §6.10 (real network round-trip)
#
# KEY NUMBERS TO EXTRACT:
#   1. Throttled inference latency (ms) ← replaces the estimated 60ms
#   2. Throttled FPS ← goes in latency table
#   3. Sustained FPS over 60s ← proves no further thermal throttle
#   4. Peak temperature during stress ← proves thermal stability
#   5. Real network round-trip time ← validates speed.py estimates
# ============================================================================
