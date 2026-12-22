> Historical reference for the original implementation. Use the [reviewer guide](README.md) for the revised evaluation.

# Glossary

A plain-language reference for every concept used in this project. Each entry is written for a
newcomer and explained in the context of this paper. Skim the **Core idea** section first; the
rest can be read on demand.

---

## Core idea

- **Object detection** — Finding and labelling objects in an image: the model outputs *bounding
  boxes* (rectangles), a *class* (person, car, …), and a *confidence* for each.

- **Edge device / cloud server** — The "edge" is the small, cheap computer at the camera (here a
  Raspberry Pi 5, CPU-only). The "cloud" is a more powerful machine reached over the network. The
  edge is constrained; the cloud is not.

- **Split computing** — Running the first part of a neural network on the edge and the rest in the
  cloud, sending the *intermediate result* over the network instead of the raw image. Splits the
  work so neither side does all of it.

- **Semantic / feature transmission** — Sending *features* (what the network computed from the
  image) instead of *pixels* (the image itself). The features are already a task-focused summary.

- **Zero-parameter / training-free** — Our method adds **no new trainable weights** and requires
  **no extra training**. It only reuses the detector the device already runs, plus simple maths
  (thresholding + quantization). Contrast with adding a learned compressor (an autoencoder), which
  has parameters and must be trained.

- **SFP (Spatial Feature Pyramid)** — Our name for the three multi-scale feature maps we pull out
  of YOLOv8n's backbone (at layers 4, 6, 9) and transmit. "Pyramid" because they are at three
  different resolutions; "spatial" because they keep spatial layout.

---

## Detector anatomy

- **YOLOv8n** — A small, fast object detector ("n" = nano). The specific model we split.

- **Backbone / neck / head** — The three stages of a detector. The **backbone** extracts features
  from the image; the **neck** fuses features across scales (an FPN); the **head** produces the
  final boxes and classes. We run backbone on the edge (layers 0–9) and neck+head in the cloud
  (layers 10–22).

- **FPN (Feature Pyramid Network)** — The neck design that combines coarse (deep) and fine
  (shallow) features so the detector handles both large and small objects.

- **Layers 4 / 6 / 9 (P3 / P4 / P5)** — The three backbone outputs the neck consumes. P3 is
  high-resolution (small objects), P5 is low-resolution/deep (large objects). These three *are*
  the SFP.

- **C2f / C3k2 / C2PSA blocks** — The internal building blocks of the YOLO backbone (C2f in
  YOLOv8, C3k2/C2PSA in YOLO11/26). You don't need their internals; just know different YOLO
  versions use different blocks, which changes where the split layers sit (4/6/9 for v8n,
  4/6/10 for YOLO11n).

- **Stride** — How much an image is downsampled at a layer. Stride 8 means an 80×80 grid from a
  640×640 input (high resolution); stride 32 → 20×20 (low resolution).

- **Channel width** — The number of feature "maps" at a layer (e.g. 64, 128, 256). More channels
  = more data to transmit. A key finding: split cost is driven by the channel width of the
  *high-resolution* layer, not by total model size.

- **Feature map / activation / tensor** — A feature map is one channel of a layer's output (a 2D
  grid of numbers, the "activations"). A tensor is the multi-dimensional array holding them
  (e.g. `[1, 64, 80, 80]` = 1 image, 64 channels, 80×80 grid).

- **Forward hook** — A PyTorch mechanism to *intercept* a layer's output during a forward pass.
  We use hooks to grab the SFP on the edge and to *inject* the received tensors into the cloud
  model at the matching layers.

---

## Compression

- **FP32 / FP16 / INT8** — Number formats: 32-bit float, 16-bit float, 8-bit integer. Fewer bits
  = smaller but coarser. We cast features to INT8 (1 byte each) to halve the payload versus FP16.

- **Quantization (per-tensor min-max)** — Mapping floating-point values into 256 integer levels
  [0, 255]. We find the tensor's min and max, compute a **scale** = (max − min)/255 and a
  **zero-point** = min, and round each value. The cloud reverses it (dequantize). "Per-tensor"
  means one scale/zero-point for the whole tensor.

- **Sparsity thresholding (τ)** — Zeroing out activations whose magnitude is below a threshold
  τ = 0.05 (small "background" values carry little information). Applied in the activations'
  *native* scale.

- **Sparsity→INT8 ordering** — The threshold must be applied *before* quantization, because a
  fixed threshold is only meaningful in the original value range; on the 0–255 integer codes it
  would prune nothing. A small but reproducibility-critical detail.

- **Payload** — The number of bytes actually sent over the network per frame. Our deployed payload
  is ~700 KB (dense INT8); ~444 KB with optional entropy coding.

- **Entropy coding (zstd) vs CSR** — Lossless ways to shrink the payload further. **zstd** is a
  general-purpose compressor (no break-even, exploits repetition/skew) — it cuts the dense INT8
  payload ~37%. **CSR** (Compressed Sparse Row) stores only non-zeros with indices; at low
  sparsity its index overhead makes the payload *bigger*, so we don't use it.

- **Autoencoder** — A small learned network (encoder + decoder) that compresses features. The
  standard "learned compression" baseline. It has parameters and must be trained — the opposite of
  our zero-parameter approach.

- **Knowledge distillation / task-aware** — Training a small model to match a bigger model's
  *outputs* rather than reconstruct inputs. We train a "task-aware" autoencoder to match the
  detector's neck features (so it preserves what matters for detection), as a fair learned
  baseline.

- **Rate–distortion–compute frontier** — A way to compare compressors on three axes at once:
  bytes sent (rate), accuracy kept (distortion), and on-device cost (compute). We plot where each
  method sits; the SFP point is the one with zero edge compute cost.

- **Feature Explosion** — When a backbone's intermediate features are *larger* than the input
  image, making split computing pointless. Dense FPN backbones (e.g. ResNet-50, 17.86 MB at INT8)
  explode; YOLOv8n's narrow high-resolution layer does not. The screening criterion is Σ C·H·W
  (channels × height × width) summed over the transmitted layers.

---

## Metrics

- **mAP@50 / mAP@50:95** — "mean Average Precision," the standard detection-accuracy score against
  human labels. @50 uses a 0.5 overlap threshold; @50:95 averages over stricter thresholds.
  Higher is better.

- **IoU (Intersection over Union)** — How much two boxes overlap (0 = none, 1 = identical). A
  detection "matches" a reference if IoU ≥ 0.5.

- **Behavioral fidelity** — Our metric for how well the *compressed* pipeline reproduces the
  *uncompressed* model's own outputs (not human labels). A weighted blend of count ratio (0.4),
  class-match F1 (0.4), and confidence preservation (0.2). Answers "does compression change the
  detector's behaviour?"

- **Detection preservation** — The simpler fraction of the baseline's detections that survive
  compression (e.g. 26,468 of 26,502 = 99.9%).

- **Greedy vs Hungarian matching** — Two ways to pair predicted boxes with reference boxes. Greedy
  takes the best available match each step; Hungarian finds the globally optimal assignment. We use
  greedy and verify Hungarian gives the same result (so greedy isn't inflating scores).

- **Agreement mAP** — Running the standard mAP evaluator but treating the *uncompressed model's*
  detections as the ground truth. An externally interpretable measure of how faithfully the
  compressed pipeline reproduces the original.

- **PSNR / SSIM** — Image-similarity measures (higher = more similar). Used in the privacy test to
  quantify how well an attacker can reconstruct the input from transmitted features.

---

## Systems & networking

- **Latency components (T_Edge, T_Tx, T_Cloud, T_RTT)** — End-to-end time = edge compute
  (T_Edge) + transmission (T_Tx) + cloud compute (T_Cloud) + network round-trip (T_RTT).

- **Fan-out** — How many camera streams one cloud server can handle. Because the SFP server runs
  only the neck+head (39.4 ms) instead of the full detector (71.7 ms), one server sustains ~1.82×
  more streams (measured 1.85–1.98×).

- **B\* (crossover bandwidth)** — The link speed (~100 Mbps) above which feature transmission beats
  a codec on single-stream latency and below which the codec wins. Defines *when* each approach is
  the right choice.

- **Bandwidth / RTT / packet loss** — Link speed (Mbps), round-trip delay (ms), and the fraction
  of lost packets (%). Our constrained test link: 1 Mbps, 150 ms RTT, 2% loss.

- **tc / netem** — Linux tools that *shape* a network link to a target bandwidth/delay/loss, so we
  can reproduce a constrained link in the lab.

- **Hardware-in-the-loop (HIL)** — Measuring over real hardware and a real (shaped) network rather
  than simulating it.

- **Throttling** — Deliberately slowing the Pi (2 cores @ 1.5 GHz) to emulate a weaker IoT
  gateway, or the Pi auto-slowing when hot.

- **PMIC / J-per-frame** — The Pi 5's power-management chip reports on-board power; we integrate it
  to get energy per frame (Joules), idle-subtracted.

- **Sequential vs pipelined FPS** — Two ways to count throughput. Sequential = 1/(sum of all
  stages). Pipelined = 1/(slowest stage), assuming stages overlap across frames (higher).

- **TCP / pickle** — TCP is the reliable network protocol we send over. `pickle` is Python's
  object serializer (used in the prototype; not safe for real deployment).

---

## Privacy

- **Feature-inversion attack** — An adversary who sees the transmitted features trains a network to
  reconstruct the original image. We test this: reconstructions are degraded (PSNR 19 dB,
  SSIM 0.57) — partial, not full, protection.

- **Threat model** — The assumptions about what an attacker can see/do. Here: an attacker on the
  wire sees the post-threshold, post-INT8 features.

- **NoPeek-style defenses** — Training methods that decorrelate transmitted features from the input
  to resist inversion. Compatible with our pipeline; left as future work.

---

## Datasets & baselines

- **COCO val2017** — The standard 5,000-image object-detection benchmark used for the main results.

- **VisDrone-DET** — An aerial (drone) surveillance dataset with tiny, dense objects, used to test
  whether the method transfers to a different visual domain.

- **JPEG / H.264 / H.265 (all-intra, CRF)** — Standard image/video codecs we compare against.
  "All-intra" = each frame coded independently; "CRF" = a quality setting. They send pixels, so the
  cloud must run the *full* detector on each decoded frame.

- **The other architectures** — Faster R-CNN, RetinaNet (both ResNet-50 FPN — they "feature
  explode"), RT-DETR (transformer, too slow on CPU), MobileNetV3-SSD (no high-res layer → blind to
  small objects), YOLO11n / YOLO26n (newer YOLOs; fewer parameters but *larger* split payload,
  illustrating that channel width, not model size, governs splittability).

---

*This glossary accompanies the paper; see `REPRODUCE.md` for how to regenerate every result.*
