# Historical reproduction notes

These instructions and numbers apply only to the original experiments. For the revised evaluation, see the [reviewer guide](README.md). The original prototype uses pickle and must not be exposed to untrusted traffic.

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

## Earlier workflow

See [REPRODUCE.md](REPRODUCE.md) for the historical protocol and [GLOSSARY.md](GLOSSARY.md) for its terminology. The manuscript source and paper directory referenced by the historical plotting and table scripts are outside the anonymous code distribution.
