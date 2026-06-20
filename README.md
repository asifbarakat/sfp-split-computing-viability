# When Zero-Parameter Split Computing Wins

Reproducibility code for *When Zero-Parameter Split Computing Wins: Training-Free Feature
Transmission for CPU-Only IoT Surveillance* (anonymized for double-blind review).

## What this is

A training-free, parameter-free split-computing pipeline for object detection on
bandwidth-constrained IoT links. Instead of bolting a learned autoencoder onto the camera,
the edge runs only the YOLOv8n backbone, extracts its native Spatial Feature Pyramid (SFP) at
layers 4/6/9, and transmits it after two parameter-free operations:

1. **Activation sparsity thresholding** (τ = 0.05, applied in the native activation scale), then
2. **Per-tensor min-max INT8 quantization**

The cloud injects the tensors via forward hooks and runs only the neck and head. The result is
a 700 KB payload (89% below the 6.2 MB capture frame; ~270 KB with optional 6-bit per-channel quantization and entropy coding),
preserving 99.9% of detections at 98.8% behavioral fidelity.

> New to split computing or any term used here? See **[GLOSSARY.md](GLOSSARY.md)** for
> plain-language definitions of every concept in the paper.

## Method at a glance

| Stage | Where | Cost |
|---|---|---|
| Backbone (layers 0–9) + SFP extraction + compress | edge | parameter-free |
| Transmit 700 KB INT8 payload | network | — |
| Dequantize + inject + neck/head (layers 10–22) | cloud | 39.4 ms (vs 71.7 ms full) |

SFP layers: `4 [64×80×80]`, `6 [128×40×40]`, `9 [256×20×20]` — all three are required (ablation).
Ordering matters: threshold must act in the native scale, so sparsity precedes INT8.

## Repository layout

**Pipeline & system:** `sfp_autoencoder.py`, `edge_client.py`, `server_node.py`,
`output_logger.py`, `pi_session.py`

**Experiments / validation:** `validate_coco_val2017.py` (large-scale fidelity + mAP),
`eval_map_awgn.py` (mAP + AWGN), `simulate_{jpeg,h26x,ablation,packet_loss,threshold_sweep,combined_pipeline,quantization}*.py`,
`measure_cloud_split.py` (fan-out / B\*), `train_sfp_autoencoder.py` + `train_taskaware_ae.py`
(learned-codec frontier), `matching_robustness_experiments.py` (entropy coding, Hungarian,
adaptive threshold), `eval_lowbit.py` (low-bit / per-channel frontier), `compression_bakeoff.py`
(lossless coder bake-off), `eval_agreement_map.py`, `eval_yolo11n_pipeline.py`,
`eval_crossfamily_pipeline.py` (RetinaNet / Faster R-CNN operator transfer),
`eval_temporal_delta.py` (temporal-delta proof-of-concept), `eval_feature_inversion.py`,
`measure_fanout.py`, `measure_jpeg_hil.py`, `measure_zstd_latency.py`, `benchmark_baselines.py`,
`probe_yolo11n.py`, `probe_yolo26n.py`, `port_resnet.py`, `port_mobilenet.py`,
`visdrone_validate.py`, `train_visdrone.py`

**Split-feasibility audit:** `audit_split_feasibility.py` (103-architecture, spec-computable
payload screen; R² = 0.97 for high-resolution channel width vs 0.59 for parameters),
`make_audit_figures.py`, `calibrate_payload.py` (analytic vs serialized payload),
`make_activation_dist.py`, `run_nanodet_pipeline.py`

**Figures & tables:** `regenerate_tables.py`, `make_{pareto,params_payload,sweep_curve,qualitative,fanout,graphical_abstract}.py`,
`paper/figures/gen_*.py`

**Paper:** `paper/` (LaTeX source, sections, tables, figures)

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

COCO val2017 and YOLOv8n weights are fetched automatically by Ultralytics on first run. A few
scripts read images from a configurable directory; point them at your COCO copy:

```bash
export COCO_VAL_DIR=/path/to/coco/images/val2017     # Windows: set COCO_VAL_DIR=...
```

## Reproducing the results

See **[REPRODUCE.md](REPRODUCE.md)** for the full, step-by-step protocol (seed 42 throughout),
including the one-boot Raspberry Pi 5 session for energy / latency / encoder measurements.

Quick smoke test of the edge→cloud path:

```bash
python server_node.py      # terminal 1
python edge_client.py      # terminal 2  -> transmits a ~700 KB INT8 payload, prints detections
```

Regenerate the data-driven table bodies from the logs in `pi5_results/`:

```bash
python regenerate_tables.py            # writes paper/tables/*.tex + a drift report
python regenerate_tables.py --check    # drift report only
```

## Key results

- **700 KB** payload (89% below the 6.2 MB capture frame); optional 6-bit per-channel + entropy coding → **~270 KB**, zero parameters.
- **99.9%** of detections preserved, **98.8%** behavioral fidelity, **0.0002** mAP@50 shift over 5,000 COCO val2017 images.
- **98.4%** fidelity on VisDrone-DET aerial imagery, and **98.8%** on a different backbone (YOLO11n), with no threshold retuning.
- The same parameter-free operator transfers **off the YOLO family** (RetinaNet and Faster R-CNN, ResNet-50): mAP-lossless against COCO ground truth.
- **7.4×** end-to-end speedup (7.8× transmission-time) over raw-frame transfer on a 1 Mbps / 150 ms / 2%-loss link; payload and fidelity invariant under Pi 5 thermal throttling.
- **1.82×** server fan-out (analytic; 1.85–1.98× measured, cloud runs neck+head only); single-stream codec crossover at B\* ≈ 100 Mbps.
- Split feasibility is set by high-resolution channel width, not parameter count (R² = 0.97 vs 0.59 for parameters, over 100+ architectures): dense FPN backbones (ResNet-50, 5.6 MB at INT8) suffer a "feature explosion".

## Notes

- The edge/cloud prototype uses `pickle` over TCP; replace with a schema-based format and TLS for deployment.
- The VisDrone fine-tuned weights are produced by `train_visdrone.py` (or provide your own `best.pt`); standard YOLO weights download automatically.

## License

MIT — see [LICENSE](LICENSE).
