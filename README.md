# When Zero-Parameter Split Computing Wins

A training-free split-feasibility screen for feature transmission in CPU-only IoT surveillance

## Start here for the revised evaluation

Use the [revision directory](revision/) for the matched COCO and VisDrone experiments and paired bootstrap. Download the directory with its subfolders intact. From the repository root, run these commands with Python 3.12 in a fresh environment.

    python -m pip install numpy
    cd revision
    python check_results.py

The check needs no camera, GPU, model weights or image downloads. It checks 18 COCO intervals and 34 matched intervals against saved draws, packet statistics for 5,000 COCO and 1,610 VisDrone images, and VisDrone micro-F1 from detection counts. A successful run ends with “VisDrone micro-F1 verified”. This checks the saved evidence. Repeating inference requires the external inputs listed in the [full reproduction instructions](revision/README.md).

## Where to check the results

SFP transmits a detector's spatial feature pyramid. The revised codec thresholds activations in their native scale, applies zero-preserving per-channel quantization and serializes the features in SFP2 packets. Zero extra parameters refers to the codec. The detector has learned weights.

| Question | Evidence |
| --- | --- |
| How close is 6-bit SFP to FP32 on COCO? | [Paired accuracy intervals](revision/analysis/paired/intervals.csv) and [image counts](revision/analysis/paired/image_counts.csv) |
| How large are the serialized packets? | [Packet statistics](revision/analysis/matched/wire.csv) and [paired differences](revision/analysis/matched/differences.csv) |
| Which images contributed to the wire comparison? | [COCO records](revision/analysis/matched/coco_images.csv) and [VisDrone records](revision/analysis/matched/vd_images.csv) |
| How did the frozen autoencoder transfer? | [Matched intervals](revision/analysis/matched/intervals.csv), [agreement counts](revision/analysis/matched/agreement.csv) and [class AP50](revision/analysis/matched/class_AP50.csv) |

On COCO val2017, 4-bit SFP averages 191.24 KiB per image versus 203.30 KiB for the task-aware autoencoder. Its packets are smaller on 4,704 images, tied on two and larger on 294. The 6-bit configuration averages 298.96 KiB and differs from FP32 by −0.007 AP50 percentage points on YOLOv8n.

On VisDrone test-dev, 6-bit SFP exceeds the frozen autoencoder by 2.808 AP50 percentage points (95% paired image bootstrap interval 2.452 to 3.235). Both image domain and detector weights changed while the autoencoder and its normalization stayed fixed. This comparison cannot isolate either change or predict the effect of retraining.

## Historical files and scope

The original scripts, requirements, logs and glossary outside revision/ document the earlier implementation. They use different settings and include an experimental pickle transport. Keep that prototype offline. Use the [historical instructions](LEGACY.md) only to interpret the earlier experiments. The revised release covers matched accuracy, packet sizes and paired uncertainty. It does not include the complete revised hardware campaign or its acquisition environment.

## License

The code is available under the [MIT license](LICENSE).
