# Matched feature coding and paired bootstrap

Run the commands from this revision directory. Python 3.12 and NumPy suffice for the first check. Use a working copy when rerunning experiments because they regenerate output files.

    python check_results.py

This verifies the recorded estimates and 95% percentile endpoints against all 2,000 saved draws, wire statistics against the individual packet lengths, and VisDrone micro-F1 against per-image TP, FP and FN. Row zero of each bootstrap_draws.csv contains the observed statistic. Later rows are draws. The saved draws permit interval checks without repeating inference. Computing AP again from boxes requires the full evaluation below.

## Inputs for full evaluation

Use Windows, CUDA PyTorch 2.6.0 and compatible torchvision, and a MinGW-w64 GCC with C++17 support. See analysis/paired/checks.json and analysis/matched/input_hashes.json for library versions. Use the repository evaluation modules in this directory. The following inputs are external to this code release. Match the checkpoint and annotation hashes in analysis/paired/input_hashes.json and analysis/matched/input_hashes.json for exact replication.

- yolov8n.pt and weights/visdrone_yolov8n.pt for the COCO and VisDrone detectors
- weights/ae_v3/ae_task_d1_r05.pt and weights/ae_v3/ae_task_d1_r05_norm_stats.pt for the COCO-trained encoder, decoder and per-channel normalization state
- datasets/coco/images/val2017 and datasets/coco/annotations/instances_val2017.json
- datasets/visdrone/VisDrone2019-DET-test-dev/images and annotations in the adjacent annotations directory

No raw imagery, pretrained weights, executable binaries or prediction caches are distributed here. b3_streaming_ae.py describes the training procedure. A new training run can change the results. The name analysis/paired refers to COCO detection accuracy and analysis/matched to VisDrone accuracy and both datasets' packet sizes.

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
