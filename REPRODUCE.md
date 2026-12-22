> Historical reference for the original implementation. Use the [reviewer guide](README.md) for the revised evaluation.

# Reproducing the SFP Split-Computing Results

This guide reproduces the non-hardware results of *When Zero-Parameter Split Computing Wins:
Training-Free Feature Transmission for CPU-Only IoT Surveillance* from a clean checkout. All
experiments use a fixed random seed (**42**). No author-identifying information is required to
run anything here. New to the terminology? See **[GLOSSARY.md](GLOSSARY.md)**.

## 1. Environment

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Versions are pinned in [requirements.txt](requirements.txt) (PyTorch 2.11, Ultralytics 8.4).
COCO val2017 and the YOLOv8n COCO weights are fetched automatically by Ultralytics on first
run. The VisDrone-fine-tuned weights are produced by `train_visdrone.py` (or point the
`VISDRONE_WEIGHTS` environment variable at an existing `best.pt`).

`compression_bakeoff.py` and `eval_lowbit.py` read raw COCO images directly; set
`COCO_VAL_DIR` to your `val2017` image folder first, e.g.
`export COCO_VAL_DIR=/path/to/coco/images/val2017` (PowerShell: `$env:COCO_VAL_DIR="..."`).

## 2. Smoke test (≈30 s, CPU)

Confirms the edge→cloud split path end-to-end. A sample input (`test_image.jpg`) is
auto-downloaded if absent.

```bash
python server_node.py        # terminal 1: cloud server (port 65432)
python edge_client.py        # terminal 2: edge node
```

Expected: the edge transmits a **~700 KB INT8** payload (sparsity τ=0.05 → per-tensor
uint8); the server dequantizes and prints detections (person ×4 + bus on the default
image). FP16 would be ~1.4 MB — the INT8 stage is what halves it.

## 3. Reproduce the result tables

Each simulation writes a timestamped JSON+TXT pair into `pi5_results/` via
`output_logger.py`. Representative runs (seed 42):

| Paper table | Script |
|---|---|
| `tab:multiimage` (COCO behavioral fidelity + mAP, n=5000) | `python validate_coco_val2017.py` |
| `tab:jpeg` (SFP vs JPEG) | `python simulate_jpeg_baseline.py` |
| `tab:jpeg` (H.264/H.265 all-intra rows) | `pip install av; python simulate_h26x_baseline.py` |
| `tab:ablation` (layer ablation) | `python simulate_ablation.py` |
| `tab:packetloss` (tensor erasure) | `python simulate_packet_loss.py` |
| `tab:sweep` (threshold sweep) | `python simulate_threshold_sweep.py` |
| `tab:ordering` (Physics Trap) | `python simulate_combined_pipeline.py` |
| `tab:int8` (quantization) | `python simulate_quantization.py` |
| `T_Cloud` + break-even (cloud full/backbone/neck+head) | `python measure_cloud_split.py` |
| `tab:payload` zstd row + Hungarian-vs-greedy + adaptive threshold (n=500) | `pip install zstandard scipy; python matching_robustness_experiments.py` |
| `tab:entropy` (lossless coder bake-off, n=200) | `pip install zstandard brotli lz4; python compression_bakeoff.py` |
| `tab:quant` (low-bit/per-channel frontier, COCO) | `python eval_lowbit.py` |
| `tab:quant` (low-bit/per-channel frontier, VisDrone) | `python eval_lowbit.py --weights weights/visdrone_yolov8n.pt --val-dir <visdrone/images/val> --data VisDrone.yaml --map` |
| YOLO11n cross-backbone pipeline (n=200) | `python eval_yolo11n_pipeline.py` |
| Cross-FAMILY operator transfer (RetinaNet & Faster R-CNN R50): VisDrone fidelity + agreement-mAP | `python eval_crossfamily_pipeline.py --map` then `--model fasterrcnn_resnet50_fpn --map` |
| Cross-FAMILY REAL-GT COCO mAP (operator accuracy cost) | `python eval_crossfamily_pipeline.py --model <m> --img-dir <coco/val2017> --coco-gt <instances_val2017.json> --conf 0.001 --limit 5000` |
| `fig:activation_dist` (activation-magnitude scale across families) | `python make_activation_dist.py` (needs `COCO_VAL_DIR`) |
| `tab:models` audit + leaderboard CSV (`fig:audit`, `tab:counterex`) | `pip install timm thop; python audit_split_feasibility.py --full` then `python make_audit_figures.py` |
| `tab:calib` (analytic vs serialized payload, 5 detectors) | `python calibrate_payload.py` |
| NanoDet-Plus cross-FAMILY pipeline (deferred; run on a clean Linux env with nanodet) | `python run_nanodet_pipeline.py --config CFG.yml --weights CKPT.pth --val-dir <coco/val2017>` |
| Task-aware distilled AE (Pareto) | `python train_taskaware_ae.py` |
| Feature-inversion privacy study | `pip install scikit-image; python eval_feature_inversion.py` |
| Measured server fan-out (CPU) | `python measure_fanout.py` |
| Pi zstd encode latency (real payload) | `python measure_zstd_latency.py` (needs `sfp_payload_sample.bin`) |
| agreement-mAP (baseline-as-GT, n=500) | `pip install pycocotools; python eval_agreement_map.py` |
| `tab:jpegtx` measured JPEG over netem (**user-run on the Linux tc/netem testbed**) | `python measure_jpeg_hil.py --server` (cloud) + `--client --host <ip>` (edge) |
| VisDrone cross-domain | `python visdrone_validate.py` |

Then regenerate the LaTeX table bodies (single source of truth) and audit them against the
manuscript:

```bash
python regenerate_tables.py          # writes paper/tables/*.tex + a drift report
python regenerate_tables.py --check  # drift report only, writes nothing
```

`regenerate_tables.py` reads the newest log per script and emits a `% Source:` provenance
line in every table, so each number traces back to a specific log file.

## 4. Learned-compression Pareto + standardized mAP (desktop GPU)

```bash
python train_sfp_autoencoder.py     # learned AE rate points + SFP point + JPEG curve -> tab:autoencoder
python make_pareto.py               # paper/figures/fig_pareto.pdf
python eval_map_awgn.py             # baseline/pipeline mAP + AWGN sweep, full val2017 @ conf 0.001 -> tab:map
```

`eval_map_awgn.py` is the single source of every mAP number (standard COCO protocol,
conf=0.001), superseding the old `map.py`/`map2.py` (which ran on coco8/coco128).
The conv encoder/decoder definitions live in `sfp_autoencoder.py`, shared with the Pi bench.

## 5. Raspberry Pi 5 — ONE batched session (energy + compute tax + T_Edge)

Everything that must touch ARM hardware is bundled in `pi_session.py`, so the Pi only boots
once. In a single SSH session (no reboot between profiles):

```bash
git pull                                    # get pi_session.py + sfp_autoencoder.py
python pi_session.py --profile stock        # energy(3 paths) + encoder latency/RAM + T_Edge

# live throttle (no reboot) -> "IoT gateway" profile:
echo 0 | sudo tee /sys/devices/system/cpu/cpu2/online
echo 0 | sudo tee /sys/devices/system/cpu/cpu3/online
sudo cpufreq-set -g userspace && sudo cpufreq-set -f 1.5GHz
python pi_session.py --profile throttled

# restore:
echo 1 | sudo tee /sys/devices/system/cpu/cpu2/online
echo 1 | sudo tee /sys/devices/system/cpu/cpu3/online
sudo cpufreq-set -g ondemand
git add pi5_results_from_pi && git commit -m "pi session" && git push
```

Energy uses the Pi 5 PMIC (`vcgencmd pmic_read_adc`), idle-subtracted (see
`measure_energy_pi5.py`, whose logic `pi_session.py` reuses). Back on the desktop, re-run
`regenerate_tables.py` + `make_pareto.py` to fold the Pi numbers into `tab:computetax`,
`tab:energy`, and the Pareto's latency annotation. The HIL `<1 Mbps` latency row was
validated over a `tc`/`netem`-shaped link (1 Mbps, 150 ms RTT, 2% loss).

## Notes
- `tab:multiimage` (n=5000 COCO) and the mAP tables come from full COCO val2017 runs; budget
  several minutes of GPU/CPU inference.
