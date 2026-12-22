#!/usr/bin/env python3
"""
sfp_autoencoder.py -- Lightweight conv encoder/decoder definitions for SFP features.

Shared module imported by BOTH:
  * train_sfp_autoencoder.py (desktop GPU) -- trains the codecs, measures payload + fidelity
  * pi_session.py            (Raspberry Pi) -- measures encoder latency + RAM on ARM

A "codec" is a per-SFP-layer encoder/decoder pair. The encoder runs on the EDGE and shrinks
a feature tensor to a smaller-channel bottleneck (transmitted, INT8-quantized); the decoder
runs on the CLOUD and reconstructs the original-shape tensor for injection into the YOLOv8n
neck. Encoders are parameterised by:
  * depth  in {1,2,3}     -- number of conv layers (this is the Table 14 "compute tax" axis)
  * ratio  in (0,1]       -- bottleneck channel fraction (this is the rate-distortion axis)

Only torch is required, so the Pi can import this with no extra dependencies.
"""

from __future__ import annotations

from pathlib import Path
import torch
import torch.nn as nn

# Native SFP tensor shapes (channels, H, W) at YOLOv8n layers 4 / 6 / 9.
SFP_SHAPES = {4: (64, 80, 80), 6: (128, 40, 40), 9: (256, 20, 20)}
LAYERS = [4, 6, 9]

# Grid evaluated in the paper.
DEPTHS = [1, 2, 3]
RATIOS = [0.5, 0.25, 0.125]


def bottleneck_channels(in_ch: int, ratio: float) -> int:
    return max(1, round(in_ch * ratio))


def _conv(cin, cout):
    return nn.Conv2d(cin, cout, kernel_size=3, padding=1)


def build_encoder(in_ch: int, depth: int, ratio: float) -> nn.Sequential:
    """Channel-reducing conv encoder (spatial dims preserved). The first conv performs the
    channel compression (in_ch -> bottleneck); additional depth adds bottleneck-space
    refinement convs (b -> b) with BatchNorm/ReLU, so compute/RAM grow modestly with depth
    (the diminishing-returns 'compute tax' axis). BatchNorm makes the deeper variants
    trainable from scratch; the final conv is left linear for clean INT8 quantization."""
    b = bottleneck_channels(in_ch, ratio)
    layers = [_conv(in_ch, b)]
    for _ in range(depth - 1):
        layers += [nn.BatchNorm2d(b), nn.ReLU(inplace=True), _conv(b, b)]
    return nn.Sequential(*layers)


def build_decoder(in_ch: int, depth: int, ratio: float) -> nn.Sequential:
    """Mirror of the encoder: bottleneck-space refinement (BatchNorm/ReLU) then a linear
    expansion conv back to the original channel count."""
    b = bottleneck_channels(in_ch, ratio)
    layers = []
    for _ in range(depth - 1):
        layers += [_conv(b, b), nn.BatchNorm2d(b), nn.ReLU(inplace=True)]
    layers += [_conv(b, in_ch)]
    return nn.Sequential(*layers)


class LayerCodec(nn.Module):
    """Encoder + decoder for a single SFP layer."""

    def __init__(self, in_ch: int, depth: int, ratio: float):
        super().__init__()
        self.encoder = build_encoder(in_ch, depth, ratio)
        self.decoder = build_decoder(in_ch, depth, ratio)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        return self.decoder(self.encoder(x))


def build_codecs(depth: int, ratio: float) -> dict[int, LayerCodec]:
    """One codec per SFP layer (4/6/9) for a given (depth, ratio)."""
    return {l: LayerCodec(SFP_SHAPES[l][0], depth, ratio) for l in LAYERS}


def load_trained_ae_codecs(
    repo: Path,
    depth: int = 1,
    ratio: float = 0.5,
    objective: str = "task",
    device: str = "cpu",
) -> tuple[dict[int, LayerCodec], dict[int, tuple[torch.Tensor, torch.Tensor]]]:
    """Load trained AE weights and exact 512-image COCO train2017 channel normalization stats."""
    r_tag = str(ratio).replace(".", "")
    ckpt_dir = Path(repo) / "weights" / "ae_v3"
    ckpt_p = ckpt_dir / f"ae_{objective}_d{depth}_r{r_tag}.pt"
    stats_p = ckpt_dir / "ae_task_d1_r05_norm_stats.pt"
    if not ckpt_p.exists():
        raise FileNotFoundError(f"Missing trained AE checkpoint: {ckpt_p}")
    if not stats_p.exists():
        raise FileNotFoundError(f"Missing AE normalization stats: {stats_p}")
    codecs = build_codecs(depth, ratio)
    sd = torch.load(ckpt_p, map_location=device, weights_only=True)
    for lid in LAYERS:
        codecs[lid].load_state_dict(sd[lid])
        codecs[lid] = codecs[lid].to(device).eval()
    raw_stats = torch.load(stats_p, map_location=device, weights_only=True)
    norm_stats = {int(lid): (mu.to(device).float(), std.to(device).float()) for lid, (mu, std) in raw_stats.items()}
    return codecs, norm_stats


# --------------------------------------------------------------------------- #
# Size / payload accounting (architecture-only; no trained weights needed)
# --------------------------------------------------------------------------- #
def encoder_param_bytes(depth: int, ratio: float) -> int:
    """Persistent edge-side RAM = total encoder parameters x 4 bytes (FP32), summed
    over the three layer encoders. This is the Table 14 'Persistent RAM' column."""
    total = 0
    for l in LAYERS:
        enc = build_encoder(SFP_SHAPES[l][0], depth, ratio)
        total += sum(p.numel() for p in enc.parameters())
    return total * 4


def payload_bytes(ratio: float) -> int:
    """Transmitted bottleneck size (INT8, 1 byte/element) summed over the 3 layers."""
    total = 0
    for l in LAYERS:
        c, h, w = SFP_SHAPES[l]
        total += bottleneck_channels(c, ratio) * h * w
    return total


# Reference points used by both the trainer and the Pi bench / paper.
SFP_INT8_PAYLOAD_KB = sum(c * h * w for c, h, w in SFP_SHAPES.values()) / 1024  # ~700 KB


if __name__ == "__main__":  # quick self-report
    print(f"SFP INT8 payload (zero-param baseline): {SFP_INT8_PAYLOAD_KB:.1f} KB")
    for d in DEPTHS:
        for r in RATIOS:
            print(f"depth={d} ratio={r:<5} "
                  f"payload={payload_bytes(r)/1024:7.1f} KB  "
                  f"enc_RAM={encoder_param_bytes(d, r)/1024:7.1f} KB")
