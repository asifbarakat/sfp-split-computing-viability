# Revision experiments and reproducibility

## Offline verification

Run the following commands in revision/ after extracting the anonymous ZIP. Use Python 3.12 without -O. The first two scripts use the standard library. The others require NumPy and, for plots, Matplotlib. Outputs from these commands go to generated/ or the console. Run on a fresh copy to keep the archived files separate from new experiments.

    python hardware/audit.py
    python regenerate_tables.py
    python -m pip install numpy matplotlib
    python check_results.py
    python analyze.py
    python verify_width.py
    python plot_hw_figures_v3.py
    python make_params_payload.py
    python make_pareto.py

The [hardware guide](hardware/README.md) explains the pass criteria and exclusions. The table generator compares 32 table bodies against saved data-row hashes in table_hashes.json. It skips blank lines and LaTeX comment lines including timestamps. The hardware figures use the trial summaries directly. Figure 14 compares the highest tested passing loads separately from the matched-load comparison. Table 30 includes demand, queue p95 and three-decimal energy values.

## Additional revision checks

Run verify_width.py for the two-predictor row in Table 8. It refits log payload on log C8 and log(C32/C8) using 93 development rows, resamples whole families, and evaluates 50 retrospective comparison rows. The archived statistics and threshold comparison are in [the ablation log](pi5_results/b2_tau0_vs_005_zstd.json).

The [packet CSV](evidence/threshold_packets.csv) contains the COCO image IDs and complete packet sizes in bytes from a repeat run on the same subset. check_results.py verifies the means, sample SDs and paired counts against the archived log.

For fresh inference, place yolov8n.pt in revision/ and supply the complete datasets/coco/images/val2017 and datasets/coco/annotations/instances_val2017.json under revision/. Run python rerun_threshold.py with the detector dependencies below. It samples 500 sorted images with seed 42, uses the fused detector, and records both thresholds at 4 and 6 bits. Inspect generated/threshold_paired.json for per-image packet sizes and aggregate detection results. This optional GPU/CPU accuracy run leaves the archived log unchanged.

## Experiment map

- Model geometry and the architecture screen use b0_verify_models.py and audit_split_feasibility_v2.py. See pi5_results/b0_model_geometry.json, audit_v2_results.json and [budget decisions](evidence/screen.csv).
- Detector accuracy, quantization, sensitivity and ordering use eval_core.py, tests_eval_core.py, eval_multi_arch_e2e.py and the b2 scripts. The ten e2e_coco JSON files retain their original sampled wire fields. The matched YOLOv8n entries in b3_matched.json supersede those fields for the two matched SFP modes and the trained AE. The audit summary b6_zero_hardware_summary.json is a historical export made before that wire update.
- The b3 scripts cover codecs, AE training and transfer. The analysis directory and instructions below cover paired inference and resampling.
- The b4_pftp_packet_loss_sim.py simulation is separate from the measured network trials. The hardware directory contains the field versions of the b4 and b5 suites. The pi5_results directory holds server logs and offline results. The pi5_results_from_pi directory holds edge and link logs.
- The three b6 privacy scripts and their summary JSONs record reconstruction, OCR and detection metrics. Source and reconstructed images are excluded from the revision directory.
- analyze.py builds the fleet, leave-family-out, link-budget and accuracy diagnostics. Selected outputs are included in evidence/ for direct inspection. Use the full-set means for the matched methods and the fixed replay sizes only for replay-specific link calculations.

The scripts for new measurements can overwrite their own logs. Run them separately with the corresponding hardware and external model and dataset inputs. Depending on the experiment, dependencies include PyTorch, torchvision, Ultralytics, OpenCV, pycocotools, SciPy, timm, effdet, PyAV, zstandard, scikit-image, facenet-pytorch and RapidOCR. The recorded Ubuntu CPU environment is separate from the CUDA inference environment.

## Matched feature coding and paired bootstrap

Run the commands from this revision directory. Python 3.12 and NumPy suffice for the first check. Use a working copy when rerunning experiments because they regenerate output files.

    python check_results.py

This verifies the recorded estimates and 95% percentile endpoints against all 2,000 saved draws, wire statistics against the individual packet lengths, and VisDrone micro-F1 against per-image TP, FP and FN. Row zero of each bootstrap_draws.csv contains the observed statistic. Later rows are draws. The saved draws permit interval checks without repeating inference. Computing AP again from boxes requires the full evaluation below.

## Inputs for full evaluation

Use Windows, CUDA PyTorch 2.6.0 and compatible torchvision, and a MinGW-w64 GCC with C++17 support. See analysis/paired/checks.json and analysis/matched/input_hashes.json for library versions. Use the repository evaluation modules in this directory. The following inputs are external to this code release. Match the checkpoint and annotation hashes in analysis/paired/input_hashes.json and analysis/matched/input_hashes.json for exact replication.

- yolov8n.pt and weights/visdrone_yolov8n.pt for the COCO and VisDrone detectors
- weights/ae_v3/ae_task_d1_r05.pt and weights/ae_v3/ae_task_d1_r05_norm_stats.pt for the COCO-trained encoder, decoder and per-channel normalization state
- datasets/coco/images/val2017 and datasets/coco/annotations/instances_val2017.json
- datasets/visdrone/VisDrone2019-DET-test-dev/images and annotations in the adjacent annotations directory

The revision directory excludes raw imagery, pretrained weights, executable binaries and prediction caches. b3_streaming_ae.py describes the training procedure. A new training run can change the results. The name analysis/paired refers to COCO detection accuracy and analysis/matched to VisDrone accuracy and both datasets' packet sizes.

## Environment and file conventions

Use a CUDA-enabled Windows environment for the original inference path. Install the matching PyTorch and torchvision builds first. The remaining recorded Python dependencies can be installed with the following command.

    python -m pip install numpy==2.5.4 opencv-python==5.1.0.95 pycocotools==2.0.11 scipy==1.18.1 ultralytics==8.4.236 zstandard==0.26.0 matplotlib==3.11.2

The recorded Python source hashes use LF line endings. A Windows editor or extraction tool may convert LF to CRLF. Compare the LF version before concluding a source file has changed. In matched tables, vd denotes VisDrone, s4 and s6 denote 4-bit and 6-bit SFP, ae denotes the frozen autoencoder and base denotes FP32. In the paired COCO tables, sfp denotes 6-bit SFP. Check the unit column when reading a contrast.

## Reproduction order

    g++ -O3 -march=native -std=c++17 -shared -static -o analysis/paired/weighted.dll analysis/paired/weighted.cpp
    python analysis/paired/predict.py
    python analysis/paired/bootstrap.py
    python analysis/paired/verify.py
    python analysis/matched/run.py
    python analysis/matched/aerial.py
    python analysis/matched/summarize.py
    python analysis/matched/sensitivity.py
    python analysis/matched/figure.py

The programs create resumable blocks under each analysis directory's cache folder. For a new dataset or checkpoint use a fresh working copy. The reruns produce NPZ draw arrays. The CSV draw files are frozen copies from the reported experiments. The full bootstrap checks weighted accumulation against pycocotools on the original sample and the first resample. AP50 uses annotated boxes. Operational F1 measures agreement with FP32 predictions. Each paired contrast resamples the same images for both paths. The seed is 20261221 for COCO accuracy and 20261222 for matched payloads and VisDrone. Prefix omissions on VisDrone are descriptive sensitivity checks. Prefixes are not verified independent scenes.

The wire CSVs record complete SFP2 packets, including metadata and checksum but excluding transport headers. The uncoded columns use bit packing for SFP and INT8 for the autoencoder. The compressed columns use zstd level 3 on unpacked symbols. Only the frozen one-layer, half-width task-aware autoencoder is compared in the matched runs.
