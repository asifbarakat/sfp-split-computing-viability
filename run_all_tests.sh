#!/bin/bash
# ============================================================================
# Pi 5 MASTER TEST RUNNER — Runs All Experiment Scripts With Output Logging
# ============================================================================
# This script runs ALL thesis experiment scripts sequentially on the Pi 5.
# Each script automatically saves its results to:
#   pi5_results/<script_name>_<timestamp>.txt   (human-readable)
#   pi5_results/<script_name>_<timestamp>.json   (machine-readable)
#
# PREREQUISITES:
#   - Pi 5 booted with Debian 12 Bookworm (headless, ARM64)
#   - thesis_env venv activated: source ~/thesis_env/bin/activate
#   - Scripts transferred to ~/thesis_tests/
#   - Model weights (yolov8n.pt, yolo11n.pt, yolo26n.pt) present
#   - coco128_images/ directory present with images
#   - Python packages: torch, ultralytics, opencv-python
#
# USAGE:
#   chmod +x run_all_tests.sh
#   ./run_all_tests.sh                 # Run all tests
#   ./run_all_tests.sh --throttled     # Apply hardware throttle first
# ============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

source ~/thesis_env/bin/activate 2>/dev/null || true

TIMESTAMP=$(date '+%Y%m%d_%H%M%S')
RESULTS_DIR="$SCRIPT_DIR/pi5_results"
mkdir -p "$RESULTS_DIR"

echo "============================================================================"
echo "  Pi 5 MASTER TEST RUNNER"
echo "  Timestamp: $(date)"
echo "  Results:   $RESULTS_DIR/"
echo "============================================================================"

# Optional hardware throttle
if [[ "$1" == "--throttled" ]]; then
    echo ""
    echo "[THROTTLE] Applying hardware throttle (2 cores, 900MHz, 1Mbps WiFi)..."
    echo 0 | sudo tee /sys/devices/system/cpu/cpu2/online > /dev/null
    echo 0 | sudo tee /sys/devices/system/cpu/cpu3/online > /dev/null
    echo 900000 | sudo tee /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq > /dev/null
    echo 900000 | sudo tee /sys/devices/system/cpu/cpu1/cpufreq/scaling_max_freq > /dev/null
    sudo wondershaper wlan0 1024 1024 2>/dev/null || echo "[WARN] wondershaper not found"
    echo "[THROTTLE] Applied. Current freq:"
    cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq
fi

# Record system info
echo ""
echo "--- SYSTEM INFO ---"
uname -a
python3 --version
python3 -c "import torch; print(f'PyTorch: {torch.__version__}')" 2>/dev/null || true
python3 -c "import ultralytics; print(f'Ultralytics: {ultralytics.__version__}')" 2>/dev/null || true

# ============================================================================
# TEST EXECUTION ORDER
# ============================================================================

TESTS=(
    "simulate_quantization.py"
    "speed.py"
    "benchmark_baselines.py"
    "simulate_threshold_sweep.py"
    "simulate_combined_pipeline.py"
    "simulate_ablation.py"
    "simulate_packet_loss.py"
    "simulate_jpeg_baseline.py"
    "validate_multi_image.py"
)

TOTAL=${#TESTS[@]}
PASSED=0
FAILED=0

for i in "${!TESTS[@]}"; do
    TEST="${TESTS[$i]}"
    IDX=$((i + 1))
    
    echo ""
    echo "============================================================================"
    echo "  [$IDX/$TOTAL] Running: $TEST"
    echo "============================================================================"
    
    if python3 "$TEST"; then
        echo "  [PASS] $TEST completed successfully"
        PASSED=$((PASSED + 1))
    else
        echo "  [FAIL] $TEST exited with error"
        FAILED=$((FAILED + 1))
    fi
    
    # Log temperature between tests (Pi-specific)
    vcgencmd measure_temp 2>/dev/null || true
    echo ""
done

# ============================================================================
# RESTORE DEFAULTS (if throttled)
# ============================================================================
if [[ "$1" == "--throttled" ]]; then
    echo ""
    echo "[RESTORE] Restoring default hardware config..."
    sudo wondershaper -ca wlan0 2>/dev/null || true
    echo 1 | sudo tee /sys/devices/system/cpu/cpu2/online > /dev/null 2>&1 || true
    echo 1 | sudo tee /sys/devices/system/cpu/cpu3/online > /dev/null 2>&1 || true
    echo 2400000 | sudo tee /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq > /dev/null 2>&1 || true
    echo 2400000 | sudo tee /sys/devices/system/cpu/cpu1/cpufreq/scaling_max_freq > /dev/null 2>&1 || true
    echo 2400000 | sudo tee /sys/devices/system/cpu/cpu2/cpufreq/scaling_max_freq > /dev/null 2>&1 || true
    echo 2400000 | sudo tee /sys/devices/system/cpu/cpu3/cpufreq/scaling_max_freq > /dev/null 2>&1 || true
    echo "[RESTORE] Done."
fi

# ============================================================================
# SUMMARY
# ============================================================================
echo ""
echo "============================================================================"
echo "  TEST SESSION COMPLETE"
echo "============================================================================"
echo "  Passed:  $PASSED / $TOTAL"
echo "  Failed:  $FAILED / $TOTAL"
echo ""
echo "  All output files:"
ls -la "$RESULTS_DIR/"*.txt "$RESULTS_DIR/"*.json 2>/dev/null | tail -30
echo ""
echo "  To review results:"
echo "    cat $RESULTS_DIR/simulate_threshold_sweep_*.txt"
echo "    python3 -m json.tool $RESULTS_DIR/simulate_threshold_sweep_*.json"
echo "============================================================================"
