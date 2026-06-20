import torch
from ultralytics import YOLO
from output_logger import ResultLogger

logger = ResultLogger("speed_latency")

logger.log("[SYSTEM] Booting Edge-to-Server Latency Simulator...")

# 1. Load the Model and create a dummy 640x640 image
model = YOLO('yolov8n.pt')
dummy_input = torch.zeros((1, 3, 640, 640))

# 2. Hook into the model to capture the exact tensor sizes
tensor_elements = []

def get_shape_hook(module, input, output):
    # numel() counts the total number of values in the tensor
    if isinstance(output, tuple):
        for t in output:
            tensor_elements.append(t.numel())
    else:
        tensor_elements.append(output.numel())

h4 = model.model.model[4].register_forward_hook(get_shape_hook)
h6 = model.model.model[6].register_forward_hook(get_shape_hook)
h9 = model.model.model[9].register_forward_hook(get_shape_hook)

# Run the dummy image to trigger the hooks
_ = model(dummy_input, verbose=False)

h4.remove(); h6.remove(); h9.remove()

# 3. Calculate Payload Sizes for both quantization levels
total_values = sum(tensor_elements)

payload_fp16_bytes = total_values * 2  # FP16: 2 bytes per element
payload_int8_bytes = total_values * 1  # INT8: 1 byte per element (deployment format)

payload_fp16_mb = payload_fp16_bytes / (1024 * 1024)
payload_int8_mb = payload_int8_bytes / (1024 * 1024)

logger.log(f"\nMULTIPLEXED TENSOR PAYLOAD SIZES:")
logger.log(f"   FP16 Payload: {payload_fp16_mb:.2f} MB ({payload_fp16_bytes/1024:.0f} KB)")
logger.log(f"   INT8 Payload: {payload_int8_mb:.2f} MB ({payload_int8_bytes/1024:.0f} KB) <- Deployment Format")
logger.log("-" * 80)

# 4. Network Simulation Profiles
# Format: "Network Type": (Bandwidth in Mbps, Baseline Ping in ms)
networks = {
    "Gigabit LAN (Perfect)": (1000.0, 2.0),
    "Good Wi-Fi (5GHz)": (150.0, 15.0),
    "Standard 4G LTE": (30.0, 45.0),
    "Degraded 3G/IoT": (5.0, 120.0),
    "Heavy Congestion (<1Mbps)": (1.0, 300.0)
}

# 5. Calculate Latency Math
# Hardware baselines — physically measured on Raspberry Pi 5 (edge_benchmark.py)
EDGE_INFERENCE_STOCK_MS = 151.72   # Pi 5 stock (4-core, 2.4 GHz): Layers 0-9 + Sparsity + INT8 (pi_session.py)
EDGE_INFERENCE_MS = 299.52         # Pi 5 throttled (2-core, 1.5 GHz) — IoT gateway emulation (pi_session.py)
SERVER_INFERENCE_MS = 39.43        # Neck+head on i5-12450H CPU, 200 iters (measure_cloud_split.py)

logger.log("\nEND-TO-END LATENCY SIMULATION")
logger.log("=" * 80)
logger.log(f"{'Network Condition':<25} | {'FP16 Tx':<10} | {'FP16 Total':<12} | {'INT8 Tx':<10} | {'INT8 Total':<12} | {'INT8 FPS':<8}")
logger.log("-" * 80)

latency_results = {}

for net_name, (bandwidth_mbps, ping_ms) in networks.items():
    bandwidth_bps = bandwidth_mbps * 1_000_000
    
    # FP16 calculations
    fp16_tx_ms = (payload_fp16_bytes * 8 / bandwidth_bps) * 1000
    fp16_total = EDGE_INFERENCE_MS + fp16_tx_ms + SERVER_INFERENCE_MS + ping_ms
    
    # INT8 calculations (deployment format)
    int8_tx_ms = (payload_int8_bytes * 8 / bandwidth_bps) * 1000
    int8_total = EDGE_INFERENCE_MS + int8_tx_ms + SERVER_INFERENCE_MS + ping_ms
    int8_fps = 1000.0 / int8_total
    
    logger.log(f"{net_name:<25} | {fp16_tx_ms:>7.1f} ms | {fp16_total:>9.1f} ms | {int8_tx_ms:>7.1f} ms | {int8_total:>9.1f} ms | {int8_fps:>5.2f}")
    
    latency_results[net_name] = {
        'bandwidth_mbps': bandwidth_mbps,
        'ping_ms': ping_ms,
        'fp16_tx_ms': round(fp16_tx_ms, 2),
        'fp16_total_ms': round(fp16_total, 2),
        'int8_tx_ms': round(int8_tx_ms, 2),
        'int8_total_ms': round(int8_total, 2),
        'int8_fps': round(int8_fps, 2),
    }

logger.log("=" * 80)
logger.log(f"\nKey Insight: INT8 halves transmission time vs FP16 with zero detection loss.")
logger.log(f"   At <1 Mbps: FP16 takes ~{payload_fp16_bytes * 8 / 1_000_000:.1f}s to transmit, INT8 takes ~{payload_int8_bytes * 8 / 1_000_000:.1f}s")

# Save structured JSON results
logger.set_result("payload_sizes", {
    "fp16_bytes": payload_fp16_bytes,
    "fp16_kb": round(payload_fp16_bytes / 1024, 0),
    "int8_bytes": payload_int8_bytes,
    "int8_kb": round(payload_int8_bytes / 1024, 0),
})
logger.set_result("assumptions", {
    "edge_inference_ms": EDGE_INFERENCE_MS,
    "server_inference_ms": SERVER_INFERENCE_MS,
})
logger.set_result("latency_table", latency_results)

logger.finalize()