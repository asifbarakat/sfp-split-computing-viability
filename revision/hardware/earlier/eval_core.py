#!/usr/bin/env python3
"""
eval_core.py — Canonical Core Library for Zero-Parameter Split Computing (SFP)
==============================================================================
Single source of truth obeying AGENTS.md Rules 1–7 across all B0–B8 benchmarks:

  1. Exact Zero-Inclusive Range-Expanded Nudged Affine Quantization (Rule 3):
       - Expands [v_min, v_max] to include 0.0 -> [v_min_tilde, v_max_tilde].
       - All-zero channel guard (delta == 0 -> s_fp16=1.0, z0=0, q=0).
       - Normal-FP16 scale floor = 6.11e-5 (> 2^-14 = 6.1035e-5, zero subnormals)
         with 1-ULP ceiling nudge ensuring float32(s_fp16) * (2^b - 1) >= delta.
       - Self-consistent z0 computed from post-FP16 scale s = float32(s_fp16).
       - Server dequantization strictly from transmitted (s_fp16, z0):
           deq = (q - z0) * s   (ZERO client-side oracle zero_mask!).
  2. Vectorized Bit-Packing (4/6/8-bit), Entropy Coding (zstd-3 / LZMA),
     Safe Binary Wire Framing (struct + CRC32, ZERO pickle, Rule 4), and
     Self-Contained UDP/PFTP Channel-Slice Chunking (<= 1,228 B/datagram).
  3. Uniform Aspect-Preserving LetterBox Geometry & Server-Side Box Un-scaling
     purely from wire header (orig_h, orig_w, pad_h, pad_w) — zero img_path access.
  4. Programmatic Ultralytics Cutset Graph Discovery & True Isolated Server
     Neck+Head + Official NMS (supports standard & end2end=True heads).
  5. Unified Detection Metric Suite (greedy & Hungarian bipartite matching,
     recall-based F, symmetric F_sym, Precision, Recall, F1, FP/FN, Mean IoU,
     and pycocotools COCOeval AP@50, AP@50:95, AP_S/M/L, per-class AP).
  6. Programmatic Hybrid 4P+4E CPU Topology Discovery & Hard Affinity Pinning
     (Win32 GetSystemCpuSetInformation & Linux sysfs, Rule 2).
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import lzma
import os
from pathlib import Path
import struct
import sys
from typing import Any, Sequence
import zlib

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn
import zstandard as zstd

# ============================================================================
# 1. Exact Range-Expanded Nudged Affine Quantization (AGENTS.md Rule 3)
# ============================================================================
# Strictly above IEEE-754 binary16 smallest positive normal (2^-14 ~= 6.1035e-5)
FP16_NORMAL_FLOOR: float = 6.11e-5


def apply_sparsity_abs(tensor: torch.Tensor, tau: float) -> torch.Tensor:
    """Zero out activations with |x| < tau."""
    if tau <= 0.0:
        return tensor
    return torch.where(tensor.abs() < tau, torch.zeros_like(tensor), tensor)


def apply_sparsity_percentile(tensor: torch.Tensor, pct: float) -> torch.Tensor:
    """Zero out the lowest-magnitude pct% of activations via O(N) quickselect."""
    if pct <= 0.0:
        return tensor
    flat = tensor.detach().abs().reshape(-1).cpu().numpy()
    n = flat.size
    if n == 0:
        return tensor
    k = int(pct / 100.0 * n)
    if k <= 0:
        return tensor
    if k >= n:
        return torch.zeros_like(tensor)
    thr = float(np.partition(flat, k)[k])
    return torch.where(tensor.abs() < thr, torch.zeros_like(tensor), tensor)


def _compute_nudged_params_1d(
    v_min: np.ndarray,
    v_max: np.ndarray,
    bits: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (s_fp16, z0_uint8) with zero-inclusive range expansion and FP16 safety."""
    if bits not in (4, 6, 8):
        raise ValueError(f"Unsupported bit-width: {bits} (expected 4, 6, or 8)")
    levels = (1 << bits) - 1

    v_min_64 = np.asarray(v_min, dtype=np.float64)
    v_max_64 = np.asarray(v_max, dtype=np.float64)

    # Zero-inclusive range expansion (critical for ReLU strictly-positive / strictly-negative)
    vmin_tilde = np.minimum(v_min_64, 0.0)
    vmax_tilde = np.maximum(v_max_64, 0.0)
    delta = vmax_tilde - vmin_tilde

    k = delta.shape[0]
    s_fp16 = np.empty(k, dtype=np.float16)
    z0 = np.empty(k, dtype=np.uint8)
    pos_inf_16 = np.float16(np.inf)

    for idx in range(k):
        d = float(delta[idx])
        if d <= 0.0:
            # All-zero guard: exact 0.0 recovery, zero NaN propagation
            s_fp16[idx] = np.float16(1.0)
            z0[idx] = np.uint8(0)
            continue

        s_raw = d / float(levels)
        s16 = np.float16(max(s_raw, FP16_NORMAL_FLOOR))
        # Ensure normal-FP16 floor holds even after float16 rounding
        while float(np.float32(s16)) < FP16_NORMAL_FLOOR:
            s16 = np.nextafter(s16, pos_inf_16)
        # 1-ULP ceiling nudge so representable span float32(s_fp16) * L strictly covers delta
        while float(np.float32(s16)) * float(levels) < d:
            s16 = np.nextafter(s16, pos_inf_16)
        if not np.isfinite(s16):
            raise FloatingPointError(f"FP16 scale overflow for delta={d}")

        s32 = float(np.float32(s16))
        # Self-consistent z0 computed from post-FP16 scale
        z = int(np.clip(np.round(-float(vmin_tilde[idx]) / s32), 0, levels))
        s_fp16[idx] = s16
        z0[idx] = np.uint8(z)

    return s_fp16, z0


def quantize_nudged(
    tensor: torch.Tensor,
    bits: int = 8,
    per_channel: bool = False,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray, torch.Tensor]:
    """
    Range-expanded nudged affine quantization with zero oracle mask.

    Args:
        tensor: Float tensor of shape (1, C, H, W) or (C, H, W) [or arbitrary when per_channel=False].
        bits: Quantization bit-width in {4, 6, 8}.
        per_channel: If True, computes (s_fp16, z0) per channel along channel dim.

    Returns:
        (q_uint8, s_fp16, z0_uint8, deq_float32) where deq_float32 is reconstructed
        STRICTLY from (q_uint8, s_fp16, z0_uint8) with zero client-side mask.
    """
    levels = (1 << bits) - 1
    x = tensor.detach().to(torch.float32)
    device = x.device

    if per_channel:
        if x.ndim == 4:
            if x.shape[0] != 1:
                raise ValueError(f"Expected batch size 1 for 4D per_channel, got {tuple(x.shape)}")
            v_min = x.amin(dim=(0, 2, 3)).cpu().numpy()
            v_max = x.amax(dim=(0, 2, 3)).cpu().numpy()
            bcast = (1, -1, 1, 1)
        elif x.ndim == 3:
            v_min = x.amin(dim=(1, 2)).cpu().numpy()
            v_max = x.amax(dim=(1, 2)).cpu().numpy()
            bcast = (-1, 1, 1)
        else:
            raise ValueError(f"per_channel=True requires 3D or 4D tensor, got shape {tuple(x.shape)}")
    else:
        v_min = np.array([float(x.min().item())], dtype=np.float64)
        v_max = np.array([float(x.max().item())], dtype=np.float64)
        bcast = (1,) * x.ndim

    s_fp16, z0_u8 = _compute_nudged_params_1d(v_min, v_max, bits)

    s_t = torch.from_numpy(s_fp16.astype(np.float32)).to(device).view(*bcast)
    z0_t = torch.from_numpy(z0_u8.astype(np.float32)).to(device).view(*bcast)

    q_f = torch.clamp(torch.round(x / s_t) + z0_t, 0.0, float(levels))
    q_u8 = q_f.to(torch.uint8)
    deq = dequantize_nudged(q_u8, s_fp16, z0_u8, per_channel=per_channel, device=device)
    return q_u8, s_fp16, z0_u8, deq


def dequantize_nudged(
    q_uint8: torch.Tensor | np.ndarray,
    s_fp16: np.ndarray,
    z0_uint8: np.ndarray,
    per_channel: bool = False,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """
    Server-side dequantization strictly from transmitted (q_uint8, s_fp16, z0_uint8).
    ZERO client-side zero_mask is accepted or used.
    """
    if isinstance(q_uint8, np.ndarray):
        q_t = torch.from_numpy(q_uint8)
        if device is not None:
            q_t = q_t.to(device)
    else:
        q_t = q_uint8 if device is None else q_uint8.to(device)
    dev = q_t.device

    if per_channel:
        if q_t.ndim == 4:
            bcast = (1, -1, 1, 1)
        elif q_t.ndim == 3:
            bcast = (-1, 1, 1)
        else:
            raise ValueError(f"per_channel=True requires 3D or 4D tensor, got {tuple(q_t.shape)}")
    else:
        bcast = (1,) * q_t.ndim

    s_t = torch.from_numpy(np.asarray(s_fp16, dtype=np.float16).astype(np.float32)).to(dev).view(*bcast)
    z0_t = torch.from_numpy(np.asarray(z0_uint8, dtype=np.uint8).astype(np.float32)).to(dev).view(*bcast)
    return (q_t.to(torch.float32) - z0_t) * s_t


def compress_sfp_tensor(
    tensor: torch.Tensor,
    tau: float = 0.05,
    bits: int = 8,
    per_channel: bool = False,
    adaptive_pct: float | None = None,
) -> dict[str, Any]:
    """Apply sparsity (static tau or adaptive percentile) + range-expanded nudged quantization."""
    if adaptive_pct is not None:
        sparse = apply_sparsity_percentile(tensor, adaptive_pct)
    else:
        sparse = apply_sparsity_abs(tensor, tau)
    sparsity_frac = float((sparse == 0).to(torch.float32).mean().item())
    q_u8, s_fp16, z0_u8, deq = quantize_nudged(sparse, bits=bits, per_channel=per_channel)
    return {
        "q": q_u8,
        "s_fp16": s_fp16,
        "z0": z0_u8,
        "deq": deq,
        "sparsity_frac": sparsity_frac,
        "bits": bits,
        "per_channel": per_channel,
    }


# ============================================================================
# 2. Vectorized Bit-Packing, Entropy Coding & Safe Binary Wire Protocol (Rule 4)
# ============================================================================
WIRE_MAGIC = b"SFP2"
WIRE_VERSION = 2
# Fixed 24-byte header:
#   4s magic | B ver_nlayers | B bits | B flags | B codec_id |
#   H orig_h | H orig_w | H pad_h | H pad_w | I body_len | I crc32
WIRE_HDR_STRUCT = struct.Struct("<4sBBBBHHHHII")
WIRE_HDR_NOCRC_STRUCT = struct.Struct("<4sBBBBHHHHI")
LAYER_DESC_STRUCT = struct.Struct("<HHHH")  # (layer_id, C, H, W) = 8 B

CODEC_TO_ID = {"none": 0, "zstd": 1, "lzma": 2}
ID_TO_CODEC = {v: k for k, v in CODEC_TO_ID.items()}
FLAG_PER_CHANNEL = 0x01
FLAG_BITPACKED = 0x02


def pack_nbits(q_uint8: np.ndarray, bits: int) -> bytes:
    """Vectorized tight bit-packing for 4-bit, 6-bit, or 8-bit uint8 arrays."""
    flat = np.ascontiguousarray(q_uint8, dtype=np.uint8).ravel()
    n = flat.size
    if bits == 8:
        return flat.tobytes()
    if bits == 4:
        if n & 1:
            flat = np.concatenate([flat, np.zeros(1, dtype=np.uint8)])
        pairs = flat.reshape(-1, 2)
        packed = ((pairs[:, 0] & 0x0F) << 4) | (pairs[:, 1] & 0x0F)
        return packed.astype(np.uint8).tobytes()
    if bits == 6:
        pad = (-n) % 4
        if pad:
            flat = np.concatenate([flat, np.zeros(pad, dtype=np.uint8)])
        g = (flat.reshape(-1, 4) & 0x3F).astype(np.uint16)
        b0 = ((g[:, 0] << 2) | (g[:, 1] >> 4)).astype(np.uint8)
        b1 = (((g[:, 1] & 0x0F) << 4) | (g[:, 2] >> 2)).astype(np.uint8)
        b2 = (((g[:, 2] & 0x03) << 6) | g[:, 3]).astype(np.uint8)
        out = np.empty((g.shape[0], 3), dtype=np.uint8)
        out[:, 0] = b0
        out[:, 1] = b1
        out[:, 2] = b2
        return out.tobytes()
    raise ValueError(f"Unsupported bit-width for packing: {bits}")


def unpack_nbits(buf: bytes | memoryview, bits: int, n_elems: int) -> np.ndarray:
    """Inverse of pack_nbits, returning a 1D uint8 array of length n_elems."""
    if bits == 8:
        arr = np.frombuffer(buf, dtype=np.uint8, count=n_elems)
        return arr.copy()
    if bits == 4:
        n_bytes = (n_elems + 1) // 2
        raw = np.frombuffer(buf, dtype=np.uint8, count=n_bytes)
        out = np.empty(n_bytes * 2, dtype=np.uint8)
        out[0::2] = (raw >> 4) & 0x0F
        out[1::2] = raw & 0x0F
        return out[:n_elems].copy()
    if bits == 6:
        n_groups = (n_elems + 3) // 4
        raw = np.frombuffer(buf, dtype=np.uint8, count=n_groups * 3).reshape(n_groups, 3)
        b0 = raw[:, 0].astype(np.uint16)
        b1 = raw[:, 1].astype(np.uint16)
        b2 = raw[:, 2].astype(np.uint16)
        out = np.empty((n_groups, 4), dtype=np.uint8)
        out[:, 0] = (b0 >> 2) & 0x3F
        out[:, 1] = (((b0 & 0x03) << 4) | (b1 >> 4)) & 0x3F
        out[:, 2] = (((b1 & 0x0F) << 2) | (b2 >> 6)) & 0x3F
        out[:, 3] = b2 & 0x3F
        return out.ravel()[:n_elems].copy()
    raise ValueError(f"Unsupported bit-width for unpacking: {bits}")


def serialize_sfp_packet(
    layer_entries: dict[int, dict[str, Any]],
    orig_h: int,
    orig_w: int,
    pad_h: int,
    pad_w: int,
    bits: int = 8,
    per_channel: bool = False,
    codec: str = "none",
    bitpack: bool = False,
    zstd_level: int = 3,
) -> tuple[bytes, dict[str, int]]:
    """
    Serialize SFP quantized tensors into a safe, self-describing binary packet (ZERO pickle).

    Returns:
        (packet_bytes, byte_breakdown) where byte_breakdown reports exact
        header_bytes, metadata_bytes, payload_bytes, and total_bytes.
    """
    if codec not in CODEC_TO_ID:
        raise ValueError(f"Unknown codec '{codec}' (expected one of {list(CODEC_TO_ID)})")
    if bitpack and codec != "none":
        # Bit-packing breaks byte-symbol alignment for entropy coders; keep explicit!
        pass

    sorted_lids = sorted(layer_entries.keys())
    n_layers = len(sorted_lids)
    if not (1 <= n_layers <= 15):
        raise ValueError(f"n_layers must be in 1..15, got {n_layers}")

    meta_parts: list[bytes] = []
    q_parts: list[bytes] = []

    for lid in sorted_lids:
        entry = layer_entries[lid]
        q_val = entry["q"]
        q_np = q_val.detach().cpu().numpy() if isinstance(q_val, torch.Tensor) else np.asarray(q_val, dtype=np.uint8)
        if q_np.ndim == 4:
            if q_np.shape[0] != 1:
                raise ValueError(f"Expected batch=1 for layer {lid}, got {q_np.shape}")
            _, c, h, w = q_np.shape
        elif q_np.ndim == 3:
            c, h, w = q_np.shape
        else:
            raise ValueError(f"Layer {lid} tensor must be 3D or 4D, got {q_np.shape}")

        s16 = np.ascontiguousarray(entry["s_fp16"], dtype=np.float16).ravel()
        z0 = np.ascontiguousarray(entry["z0"], dtype=np.uint8).ravel()
        expected_k = c if per_channel else 1
        if s16.size != expected_k or z0.size != expected_k:
            raise ValueError(
                f"Layer {lid} quant param size mismatch: got ({s16.size}, {z0.size}), expected {expected_k}"
            )

        meta_parts.append(LAYER_DESC_STRUCT.pack(lid, c, h, w))
        meta_parts.append(s16.astype("<f2").tobytes())
        meta_parts.append(z0.tobytes())

        if bitpack and bits < 8:
            q_parts.append(pack_nbits(q_np, bits))
        else:
            q_parts.append(np.ascontiguousarray(q_np, dtype=np.uint8).tobytes())

    meta_bytes = b"".join(meta_parts)
    raw_q_bytes = b"".join(q_parts)

    if codec == "none":
        coded_q_bytes = raw_q_bytes
    elif codec == "zstd":
        coded_q_bytes = zstd.ZstdCompressor(level=zstd_level).compress(raw_q_bytes)
    elif codec == "lzma":
        coded_q_bytes = lzma.compress(raw_q_bytes)
    else:
        raise ValueError(f"Unhandled codec: {codec}")

    body = meta_bytes + coded_q_bytes
    flags = (FLAG_PER_CHANNEL if per_channel else 0) | (FLAG_BITPACKED if (bitpack and bits < 8) else 0)
    ver_nl = ((WIRE_VERSION & 0x0F) << 4) | (n_layers & 0x0F)

    hdr_nocrc = WIRE_HDR_NOCRC_STRUCT.pack(
        WIRE_MAGIC,
        ver_nl,
        bits,
        flags,
        CODEC_TO_ID[codec],
        int(orig_h),
        int(orig_w),
        int(pad_h),
        int(pad_w),
        len(body),
    )
    crc = zlib.crc32(hdr_nocrc)
    crc = zlib.crc32(body, crc) & 0xFFFFFFFF
    packet = hdr_nocrc + struct.pack("<I", crc) + body

    breakdown = {
        "header_bytes": WIRE_HDR_STRUCT.size,
        "metadata_bytes": len(meta_bytes),
        "raw_q_bytes": len(raw_q_bytes),
        "payload_bytes": len(coded_q_bytes),
        "total_bytes": len(packet),
    }
    return packet, breakdown


def deserialize_sfp_packet(
    packet: bytes | bytearray | memoryview,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """
    Validate CRC32 and deserialize an SFP2 binary packet into dequantized server tensors
    plus geometry metadata (orig_h, orig_w, pad_h, pad_w). ZERO pickle, ZERO oracle mask.
    """
    mv = memoryview(packet)
    if len(mv) < WIRE_HDR_STRUCT.size:
        raise ValueError(f"Truncated SFP packet: {len(mv)} < {WIRE_HDR_STRUCT.size}")

    (
        magic,
        ver_nl,
        bits,
        flags,
        codec_id,
        orig_h,
        orig_w,
        pad_h,
        pad_w,
        body_len,
        expected_crc,
    ) = WIRE_HDR_STRUCT.unpack_from(mv, 0)

    if magic != WIRE_MAGIC:
        raise ValueError(f"Invalid SFP magic: {magic!r}")
    ver = (ver_nl >> 4) & 0x0F
    n_layers = ver_nl & 0x0F
    if ver != WIRE_VERSION:
        raise ValueError(f"Unsupported SFP wire version: {ver}")
    if len(mv) != WIRE_HDR_STRUCT.size + body_len:
        raise ValueError(f"SFP packet length mismatch: got {len(mv)}, expected {WIRE_HDR_STRUCT.size + body_len}")

    hdr_nocrc = mv[: WIRE_HDR_NOCRC_STRUCT.size]
    body = mv[WIRE_HDR_STRUCT.size :]
    actual_crc = zlib.crc32(body, zlib.crc32(hdr_nocrc)) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise ValueError(f"SFP CRC32 mismatch: expected 0x{expected_crc:08X}, got 0x{actual_crc:08X}")

    per_channel = bool(flags & FLAG_PER_CHANNEL)
    bitpacked = bool(flags & FLAG_BITPACKED)
    if codec_id not in ID_TO_CODEC:
        raise ValueError(f"Unknown codec_id: {codec_id}")
    codec = ID_TO_CODEC[codec_id]

    offset = 0
    layer_specs: list[tuple[int, int, int, int, np.ndarray, np.ndarray]] = []
    for _ in range(n_layers):
        lid, c, h, w = LAYER_DESC_STRUCT.unpack_from(body, offset)
        offset += LAYER_DESC_STRUCT.size
        k = c if per_channel else 1
        s_end = offset + 2 * k
        z_end = s_end + k
        s16 = np.frombuffer(body[offset:s_end], dtype="<f2").astype(np.float16).copy()
        z0 = np.frombuffer(body[s_end:z_end], dtype=np.uint8).copy()
        offset = z_end
        layer_specs.append((lid, c, h, w, s16, z0))

    coded_q = bytes(body[offset:])
    if codec == "none":
        raw_q = coded_q
    elif codec == "zstd":
        raw_q = zstd.ZstdDecompressor().decompress(coded_q)
    elif codec == "lzma":
        raw_q = lzma.decompress(coded_q)
    else:
        raise ValueError(f"Unhandled codec: {codec}")

    q_mv = memoryview(raw_q)
    q_off = 0
    tensors: dict[int, torch.Tensor] = {}
    q_arrays: dict[int, np.ndarray] = {}
    quant_params: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    for lid, c, h, w, s16, z0 in layer_specs:
        n_elems = c * h * w
        if bitpacked and bits < 8:
            if bits == 6:
                n_bytes = ((n_elems + 3) // 4) * 3
            elif bits == 4:
                n_bytes = (n_elems + 1) // 2
            else:
                raise ValueError(f"Unsupported bitpacked width: {bits}")
            q_flat = unpack_nbits(q_mv[q_off : q_off + n_bytes], bits, n_elems)
            q_off += n_bytes
        else:
            q_flat = np.frombuffer(q_mv[q_off : q_off + n_elems], dtype=np.uint8).copy()
            q_off += n_elems

        q_4d = q_flat.reshape(1, c, h, w)
        q_arrays[lid] = q_4d
        quant_params[lid] = (s16, z0)
        tensors[lid] = dequantize_nudged(q_4d, s16, z0, per_channel=per_channel, device=device)

    return {
        "tensors": tensors,
        "q_arrays": q_arrays,
        "quant_params": quant_params,
        "orig_h": orig_h,
        "orig_w": orig_w,
        "pad_h": pad_h,
        "pad_w": pad_w,
        "bits": bits,
        "per_channel": per_channel,
        "bitpacked": bitpacked,
        "codec": codec,
    }


# --- Self-Contained UDP/PFTP Channel-Slice Chunker (Rule 4 & R4.8) ---
# Each datagram <= max_mtu_payload (default 1,228 B) embeds its own inline (s_fp16, z0)
# for channels [c_start, c_end) + geometry + CRC32 -> ZERO single-point-of-failure header!
UDP_MAGIC = b"SFU2"
# 4s magic | I frame_id | 11xH (layer_id, chunk_id, total_chunks, c_start, c_end,
# H, W, orig_h, orig_w, pad_h, pad_w) | B bits | B flags | H payload_len | I crc32 => 38 bytes
UDP_HDR_STRUCT = struct.Struct("<4sIHHHHHHHHHHHBBHI")
UDP_HDR_NOCRC_STRUCT = struct.Struct("<4sIHHHHHHHHHHHBBH")


def chunk_sfp_udp(
    layer_entries: dict[int, dict[str, Any]],
    frame_id: int,
    orig_h: int,
    orig_w: int,
    pad_h: int,
    pad_w: int,
    bits: int = 6,
    per_channel: bool = True,
    max_datagram_bytes: int = 1228,
) -> list[bytes]:
    """
    Split SFP layers into self-contained UDP/PFTP datagrams (<= max_datagram_bytes each).
    Every datagram carries inline (s_fp16, z0) for its channel/spatial slice + CRC32,
    eliminating any single-point-of-failure metadata packet under burst packet loss.
    """
    chunks_meta: list[tuple[int, int, int, int, int, bytes]] = []
    hdr_sz = UDP_HDR_STRUCT.size
    flags = FLAG_PER_CHANNEL if per_channel else 0
    if bits < 8:
        flags |= FLAG_BITPACKED

    for lid in sorted(layer_entries.keys()):
        entry = layer_entries[lid]
        q_val = entry["q"]
        q_np = q_val.detach().cpu().numpy() if isinstance(q_val, torch.Tensor) else np.asarray(q_val, dtype=np.uint8)
        if q_np.ndim == 4:
            q_np = q_np[0]
        c_tot, h, w = q_np.shape
        s16 = np.ascontiguousarray(entry["s_fp16"], dtype=np.float16).ravel()
        z0 = np.ascontiguousarray(entry["z0"], dtype=np.uint8).ravel()

        # Pack whole channels if 1 channel fits in max_datagram_bytes; otherwise split rows
        # within a single channel (still self-contained with its 3-byte inline (s_fp16, z0)).
        bytes_per_chan = ((h * w * bits) + 7) // 8 + (3 if per_channel else 0)
        avail = max_datagram_bytes - hdr_sz - 4 - (0 if per_channel else 3)

        if bytes_per_chan <= avail:
            # Group integer number of channels per datagram (verifying exact packed byte length)
            c_step = max(1, avail // bytes_per_chan)
            while c_step > 1 and (len(pack_nbits(np.zeros((c_step, h, w), dtype=np.uint8), bits)) + (3 * c_step if per_channel else 0)) > avail:
                c_step -= 1
            for c0 in range(0, c_tot, c_step):
                c1 = min(c_tot, c0 + c_step)
                s_slice = s16[c0:c1] if per_channel else s16[:1]
                z_slice = z0[c0:c1] if per_channel else z0[:1]
                q_bytes = pack_nbits(q_np[c0:c1], bits)
                # Pack inline row_start=0, row_end=h (4 B) + scales + q_bytes
                body = struct.pack("<HH", 0, h) + s_slice.astype("<f2").tobytes() + z_slice.tobytes() + q_bytes
                chunks_meta.append((lid, c0, c1, h, w, body))
        else:
            # Split single channel into row bands (e.g., P3 80x80 at 6-bit = 4,800 B -> 4-5 packets)
            inline_meta = 4 + 3  # (row_start, row_end) + 1 channel (s_fp16, z0)
            row_avail = max_datagram_bytes - hdr_sz - inline_meta
            bytes_per_row = max(1, ((w * bits) + 7) // 8)
            r_step = max(1, row_avail // bytes_per_row)
            # Adjust r_step if exact packing rounds slightly up
            while r_step > 1 and len(pack_nbits(np.zeros((r_step, w), dtype=np.uint8), bits)) > row_avail:
                r_step -= 1
            for c_idx in range(c_tot):
                s_slice = s16[c_idx : c_idx + 1] if per_channel else s16[:1]
                z_slice = z0[c_idx : c_idx + 1] if per_channel else z0[:1]
                for r0 in range(0, h, r_step):
                    r1 = min(h, r0 + r_step)
                    q_bytes = pack_nbits(q_np[c_idx, r0:r1, :], bits)
                    body = struct.pack("<HH", r0, r1) + s_slice.astype("<f2").tobytes() + z_slice.tobytes() + q_bytes
                    chunks_meta.append((lid, c_idx, c_idx + 1, h, w, body))

    total_chunks = len(chunks_meta)
    datagrams: list[bytes] = []
    for chunk_id, (lid, c0, c1, h, w, body) in enumerate(chunks_meta):
        hdr_nocrc = UDP_HDR_NOCRC_STRUCT.pack(
            UDP_MAGIC,
            int(frame_id),
            int(lid),
            int(chunk_id),
            int(total_chunks),
            int(c0),
            int(c1),
            int(h),
            int(w),
            int(orig_h),
            int(orig_w),
            int(pad_h),
            int(pad_w),
            int(bits),
            int(flags),
            len(body),
        )
        crc = zlib.crc32(body, zlib.crc32(hdr_nocrc)) & 0xFFFFFFFF
        pkt = hdr_nocrc + struct.pack("<I", crc) + body
        if len(pkt) > max_datagram_bytes:
            raise AssertionError(f"UDP datagram exceeded MTU budget: {len(pkt)} > {max_datagram_bytes}")
        datagrams.append(pkt)
    return datagrams


def reassemble_sfp_udp(
    datagrams: Sequence[bytes],
    layer_shapes: dict[int, tuple[int, int, int]],
    concealment: str = "zero",
    prev_tensors: dict[int, torch.Tensor] | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """
    Reassemble self-contained UDP/PFTP datagrams with CRC32 validation and zero-parameter
    loss concealment ('zero', 'spatial', or 'temporal').
    """
    recon: dict[int, np.ndarray] = {
        lid: np.zeros((c, h, w), dtype=np.float32) for lid, (c, h, w) in layer_shapes.items()
    }
    mask_rx: dict[int, np.ndarray] = {
        lid: np.zeros((c, h, w), dtype=bool) for lid, (c, h, w) in layer_shapes.items()
    }
    geom: dict[str, int] = {}
    valid_pkts = 0
    corrupted_pkts = 0
    total_expected = 0

    for pkt in datagrams:
        mv = memoryview(pkt)
        if len(mv) < UDP_HDR_STRUCT.size:
            corrupted_pkts += 1
            continue
        (
            magic,
            frame_id,
            lid,
            chunk_id,
            total_chunks,
            c0,
            c1,
            h,
            w,
            orig_h,
            orig_w,
            pad_h,
            pad_w,
            bits,
            flags,
            plen,
            expected_crc,
        ) = UDP_HDR_STRUCT.unpack_from(mv, 0)
        if magic != UDP_MAGIC or len(mv) != UDP_HDR_STRUCT.size + plen:
            corrupted_pkts += 1
            continue
        body = mv[UDP_HDR_STRUCT.size :]
        actual_crc = zlib.crc32(body, zlib.crc32(mv[: UDP_HDR_NOCRC_STRUCT.size])) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            corrupted_pkts += 1
            continue

        valid_pkts += 1
        total_expected = max(total_expected, total_chunks)
        if not geom:
            geom = {"frame_id": frame_id, "orig_h": orig_h, "orig_w": orig_w, "pad_h": pad_h, "pad_w": pad_w}
        if lid not in recon:
            continue

        per_channel = bool(flags & FLAG_PER_CHANNEL)
        r0, r1 = struct.unpack_from("<HH", body, 0)
        k = (c1 - c0) if per_channel else 1
        off = 4
        s16 = np.frombuffer(body[off : off + 2 * k], dtype="<f2").astype(np.float32)
        off += 2 * k
        z0 = np.frombuffer(body[off : off + k], dtype=np.uint8).astype(np.float32)
        off += k
        n_elems = (c1 - c0) * (r1 - r0) * w
        q_flat = unpack_nbits(body[off:], bits, n_elems).reshape(c1 - c0, r1 - r0, w).astype(np.float32)
        s_b = s16.reshape(-1, 1, 1) if per_channel else s16.reshape(1, 1, 1)
        z_b = z0.reshape(-1, 1, 1) if per_channel else z0.reshape(1, 1, 1)
        recon[lid][c0:c1, r0:r1, :] = (q_flat - z_b) * s_b
        mask_rx[lid][c0:c1, r0:r1, :] = True

    # Apply concealment to missing elements
    for lid, arr in recon.items():
        m = mask_rx[lid]
        if m.all():
            continue
        if concealment == "zero":
            pass  # already 0.0
        elif concealment == "temporal" and prev_tensors is not None and lid in prev_tensors:
            prev_np = prev_tensors[lid].detach().cpu().numpy()[0]
            arr[~m] = prev_np[~m]
        elif concealment == "spatial":
            # Row-band vertical linear interpolation from nearest valid neighbor rows within same channel
            c_tot, h, w = arr.shape
            for c_idx in range(c_tot):
                valid_rows = np.where(m[c_idx].all(axis=1))[0]
                if valid_rows.size == 0 or valid_rows.size == h:
                    continue
                miss_rows = np.where(~m[c_idx].all(axis=1))[0]
                for mr in miss_rows:
                    pos = int(np.searchsorted(valid_rows, mr))
                    if pos == 0:
                        arr[c_idx, mr] = arr[c_idx, valid_rows[0]]
                    elif pos >= valid_rows.size:
                        arr[c_idx, mr] = arr[c_idx, valid_rows[-1]]
                    else:
                        r_lo, r_hi = valid_rows[pos - 1], valid_rows[pos]
                        alpha = (mr - r_lo) / float(r_hi - r_lo)
                        arr[c_idx, mr] = (1.0 - alpha) * arr[c_idx, r_lo] + alpha * arr[c_idx, r_hi]

    tensors = {
        lid: torch.from_numpy(arr[None, ...]).to(device=device, dtype=torch.float32)
        for lid, arr in recon.items()
    }
    return {
        "tensors": tensors,
        "valid_packets": valid_pkts,
        "corrupted_packets": corrupted_pkts,
        "total_expected_packets": total_expected,
        "received_elem_frac": float(
            sum(int(m.sum()) for m in mask_rx.values()) / max(1, sum(m.size for m in mask_rx.values()))
        ),
        **geom,
    }


# ============================================================================
# 3. Uniform LetterBox Geometry & Header-Only Box Un-scaling (Rule 4)
# ============================================================================
def letterbox_image(
    img_bgr: np.ndarray,
    new_shape: int | tuple[int, int] = 640,
    stride: int = 32,
    auto: bool = False,
    scaleup: bool = True,
    pad_val: int = 114,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Ultralytics-exact aspect-preserving LetterBox transform.
      auto=False -> canonical fixed square (640x640)
      auto=True  -> minimum stride-32 rectangle (e.g., 480x640 for 4:3 images)
    """
    orig_h, orig_w = img_bgr.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    r = min(new_shape[0] / orig_h, new_shape[1] / orig_w)
    if not scaleup:
        r = min(r, 1.0)

    new_unpad_w = max(round(orig_w * r), 1)
    new_unpad_h = max(round(orig_h * r), 1)
    dw = float(new_shape[1] - new_unpad_w)
    dh = float(new_shape[0] - new_unpad_h)
    if auto:
        dw = float(np.mod(dw, stride))
        dh = float(np.mod(dh, stride))

    dw /= 2.0
    dh /= 2.0
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)

    if (orig_w, orig_h) != (new_unpad_w, new_unpad_h):
        resized = cv2.resize(img_bgr, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = img_bgr

    img_lb = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(pad_val, pad_val, pad_val),
    )
    lb_h, lb_w = img_lb.shape[:2]
    meta = {
        "orig_h": int(orig_h),
        "orig_w": int(orig_w),
        "lb_h": int(lb_h),
        "lb_w": int(lb_w),
        "pad_h": int(top),
        "pad_w": int(left),
        "pad_bottom": int(bottom),
        "pad_right": int(right),
        "gain_y": float(new_unpad_h / orig_h),
        "gain_x": float(new_unpad_w / orig_w),
    }
    return img_lb, meta


def load_benchmark_image(repo_dir: Path | None = None) -> tuple[np.ndarray, str]:
    """Load real benchmark BGR image safely on fresh git clones (test_image.jpg or ultralytics bus.jpg)."""
    candidates: list[Path] = []
    if repo_dir is not None:
        candidates.append(Path(repo_dir) / "test_image.jpg")
    try:
        import ultralytics
        candidates.append(Path(ultralytics.__file__).resolve().parent / "assets" / "bus.jpg")
    except Exception:
        pass
    for cand in candidates:
        if cand.exists():
            im = cv2.imread(str(cand))
            if im is not None:
                return im, str(cand.name)
    raise FileNotFoundError(f"No benchmark image found in {[str(c) for c in candidates]}")


def bgr_to_model_tensor(img_lb_bgr: np.ndarray, device: str | torch.device = "cpu") -> torch.Tensor:
    """Convert HWC uint8 BGR image to (1, 3, H, W) float32 RGB tensor in [0, 1]."""
    rgb = img_lb_bgr[..., ::-1]
    arr = np.ascontiguousarray(rgb.transpose(2, 0, 1))
    return torch.from_numpy(arr).to(device=device, dtype=torch.float32).unsqueeze(0).div_(255.0)


def unscale_boxes_from_header(
    boxes_xyxy: np.ndarray | torch.Tensor,
    lb_shape: tuple[int, int],
    orig_h: int,
    orig_w: int,
    pad_h: int | None = None,
    pad_w: int | None = None,
) -> np.ndarray:
    """
    Map [x1, y1, x2, y2] detections from LetterBox coordinates back to original
    image pixel coordinates strictly using header fields (zero img_path access).
    Matches ultralytics.utils.ops.scale_boxes down to exact rounding.
    """
    if isinstance(boxes_xyxy, torch.Tensor):
        boxes = boxes_xyxy.detach().cpu().numpy().astype(np.float32, copy=True)
    else:
        boxes = np.asarray(boxes_xyxy, dtype=np.float32).copy()

    if boxes.size == 0:
        return boxes.reshape(0, 4)

    lb_h, lb_w = int(lb_shape[0]), int(lb_shape[1])
    gain = min(lb_h / orig_h, lb_w / orig_w)
    new_h = max(round(orig_h * gain), 1)
    new_w = max(round(orig_w * gain), 1)
    gain_y = new_h / orig_h
    gain_x = new_w / orig_w

    px = float(pad_w) if pad_w is not None else float(round((lb_w - new_w) / 2.0 - 0.1))
    py = float(pad_h) if pad_h is not None else float(round((lb_h - new_h) / 2.0 - 0.1))

    boxes[:, [0, 2]] -= px
    boxes[:, [1, 3]] -= py
    boxes[:, [0, 2]] /= gain_x
    boxes[:, [1, 3]] /= gain_y

    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, float(orig_w))
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, float(orig_h))
    return boxes


# ============================================================================
# 4. Programmatic Model Graph Cutset & Isolated Server Neck+Head + NMS (Rule 4)
# ============================================================================
def discover_ultralytics_split(
    net: nn.Module,
    split_after: int | None = None,
) -> dict[str, Any]:
    """
    Programmatically trace an Ultralytics DetectionModel module graph to find the
    exact minimal skip-connection cutset between edge backbone and server neck+head.
    Zero hardcoded layer indices!
    """
    modules = list(net.model)
    first_upsample = None
    for m in modules:
        if isinstance(m, nn.Upsample):
            first_upsample = int(m.i)
            break

    if split_after is not None:
        backbone_last = int(split_after)
    elif first_upsample is not None:
        backbone_last = first_upsample - 1
    else:
        raise RuntimeError("Could not locate FPN Upsample boundary; pass split_after explicitly.")

    if not (0 <= backbone_last < len(modules) - 1):
        raise ValueError(f"Invalid backbone_last={backbone_last} for {len(modules)} layers")

    cutset: set[int] = set()
    for m in modules:
        if m.i <= backbone_last:
            continue
        deps = [m.f] if isinstance(m.f, int) else list(m.f)
        for d in deps:
            src = (m.i - 1) if d == -1 else int(d)
            if src <= backbone_last:
                cutset.add(src)

    split_layers = sorted(cutset)
    if not split_layers:
        raise RuntimeError(f"Empty cutset for backbone_last={backbone_last}")

    # Formal graph closure check: verify every neck/head input is either in split_layers or computed > backbone_last
    available = set(split_layers)
    for m in modules:
        if m.i <= backbone_last:
            continue
        deps = [m.f] if isinstance(m.f, int) else list(m.f)
        for d in deps:
            src = (m.i - 1) if d == -1 else int(d)
            if src not in available:
                raise AssertionError(
                    f"Graph closure violation: layer {m.i} ({type(m).__name__}) requires layer {src}, "
                    f"which is neither in cutset {split_layers} nor computed on server."
                )
        available.add(int(m.i))

    edge_params = sum(p.numel() for m in modules if m.i <= backbone_last for p in m.parameters())
    server_params = sum(p.numel() for m in modules if m.i > backbone_last for p in m.parameters())
    head = modules[-1]
    end2end = bool(getattr(net, "end2end", False) or getattr(head, "end2end", False))
    strides = [int(s) for s in head.stride.tolist()] if hasattr(head, "stride") else [8, 16, 32]

    return {
        "backbone_last": backbone_last,
        "first_upsample": first_upsample,
        "split_layers": split_layers,
        "split_layer_types": {lid: type(modules[lid]).__name__ for lid in split_layers},
        "total_layers": len(modules),
        "edge_params": int(edge_params),
        "server_params": int(server_params),
        "total_params": int(edge_params + server_params),
        "end2end": end2end,
        "strides": strides,
    }


@torch.no_grad()
def run_ultralytics_backbone(
    net: nn.Module,
    x: torch.Tensor,
    split_info: dict[str, Any],
) -> dict[int, torch.Tensor]:
    """Execute ONLY edge backbone layers (0 .. backbone_last), returning cutset tensors."""
    backbone_last = split_info["backbone_last"]
    save_set = set(net.save) | set(split_info["split_layers"])
    y: list[torch.Tensor | None] = []
    cur = x
    for m in net.model:
        if m.i > backbone_last:
            break
        if m.f != -1:
            cur = y[m.f] if isinstance(m.f, int) else [cur if j == -1 else y[j] for j in m.f]
        cur = m(cur)
        y.append(cur if m.i in save_set else None)
    return {lid: y[lid] for lid in split_info["split_layers"]}


def _postprocess_ultralytics_raw(
    raw_pred: Any,
    net: nn.Module,
    conf: float,
    iou: float,
    max_det: int,
    end2end: bool,
    orig_shape: tuple[int, int] | None = None,
    lb_shape: tuple[int, int] | None = None,
    pad_hw: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run official Ultralytics NMS + optional header-only coordinate un-scaling."""
    from ultralytics.utils.nms import non_max_suppression

    pred_cpu = (raw_pred[0] if isinstance(raw_pred, (tuple, list)) else raw_pred).detach().cpu()
    dets = non_max_suppression(
        pred_cpu,
        conf_thres=conf,
        iou_thres=iou,
        agnostic=False,
        max_det=max_det,
        nc=0,
        end2end=end2end,
        max_time_img=10.0,
    )[0]

    if dets is None or len(dets) == 0:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )

    arr = dets.detach().cpu().numpy()
    boxes = arr[:, :4].astype(np.float32, copy=True)
    scores = arr[:, 4].astype(np.float32, copy=True)
    classes = arr[:, 5].astype(np.int64, copy=True)

    if orig_shape is not None:
        if lb_shape is None:
            raise ValueError("lb_shape is required when unscaling to orig_shape")
        ph, pw = pad_hw if pad_hw is not None else (None, None)
        boxes = unscale_boxes_from_header(boxes, lb_shape, orig_shape[0], orig_shape[1], pad_h=ph, pad_w=pw)

    return boxes, scores, classes


@torch.no_grad()
def run_ultralytics_neckhead(
    net: nn.Module,
    sfp_tensors: dict[int, torch.Tensor],
    split_info: dict[str, Any],
    conf: float = 0.25,
    iou: float = 0.7,
    max_det: int = 300,
    orig_shape: tuple[int, int] | None = None,
    lb_shape: tuple[int, int] | None = None,
    pad_hw: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Execute ONLY isolated server neck+head layers (> backbone_last) + official NMS.
    Zero backbone layers are executed.
    """
    backbone_last = split_info["backbone_last"]
    y: list[torch.Tensor | None] = [None] * (backbone_last + 1)
    for lid in split_info["split_layers"]:
        y[lid] = sfp_tensors[lid]

    cur = y[backbone_last]
    for m in net.model:
        if m.i <= backbone_last:
            continue
        if m.f != -1:
            cur = y[m.f] if isinstance(m.f, int) else [cur if j == -1 else y[j] for j in m.f]
        cur = m(cur)
        y.append(cur if m.i in net.save else None)

    if orig_shape is not None and lb_shape is None:
        # Infer LetterBox (H, W) directly from the finest transmitted pyramid tensor and finest stride
        finest_lid = min(split_info["split_layers"])
        s_min = min(split_info["strides"])
        t_fine = sfp_tensors[finest_lid]
        lb_shape = (int(t_fine.shape[-2] * s_min), int(t_fine.shape[-1] * s_min))

    return _postprocess_ultralytics_raw(
        cur,
        net,
        conf=conf,
        iou=iou,
        max_det=max_det,
        end2end=split_info["end2end"],
        orig_shape=orig_shape,
        lb_shape=lb_shape,
        pad_hw=pad_hw,
    )


@torch.no_grad()
def run_ultralytics_full(
    net: nn.Module,
    x: torch.Tensor,
    conf: float = 0.25,
    iou: float = 0.7,
    max_det: int = 300,
    orig_shape: tuple[int, int] | None = None,
    pad_hw: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full detector forward + identical official NMS + optional un-scaling."""
    head = net.model[-1]
    end2end = bool(getattr(net, "end2end", False) or getattr(head, "end2end", False))
    raw_pred = net(x)
    lb_shape = (int(x.shape[-2]), int(x.shape[-1]))
    return _postprocess_ultralytics_raw(
        raw_pred,
        net,
        conf=conf,
        iou=iou,
        max_det=max_det,
        end2end=end2end,
        orig_shape=orig_shape,
        lb_shape=lb_shape,
        pad_hw=pad_hw,
    )


# ============================================================================
# 5. Unified Detection Metric Suite (R4.4 — Zero Empty-Frame / FP Contradictions)
# ============================================================================
def box_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Vectorized pairwise IoU matrix of shape (len(boxes1), len(boxes2))."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    b1 = np.asarray(boxes1, dtype=np.float64)
    b2 = np.asarray(boxes2, dtype=np.float64)
    x1 = np.maximum(b1[:, None, 0], b2[None, :, 0])
    y1 = np.maximum(b1[:, None, 1], b2[None, :, 1])
    x2 = np.minimum(b1[:, None, 2], b2[None, :, 2])
    y2 = np.minimum(b1[:, None, 3], b2[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    a1 = np.maximum(0.0, b1[:, 2] - b1[:, 0]) * np.maximum(0.0, b1[:, 3] - b1[:, 1])
    a2 = np.maximum(0.0, b2[:, 2] - b2[:, 0]) * np.maximum(0.0, b2[:, 3] - b2[:, 1])
    union = a1[:, None] + a2[None, :] - inter
    return np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0).astype(np.float32)


def compute_detection_metrics(
    base_dets: tuple[np.ndarray, np.ndarray, np.ndarray],
    comp_dets: tuple[np.ndarray, np.ndarray, np.ndarray],
    iou_thr: float = 0.5,
    mode: str = "hungarian",
) -> dict[str, float | int]:
    """
    Compute complete per-image self-referential fidelity & standard detection metrics.

    Args:
        base_dets: (boxes_xyxy [Nb,4], scores [Nb], classes [Nb]) from uncompressed baseline.
        comp_dets: (boxes_xyxy [Nc,4], scores [Nc], classes [Nc]) from compressed/split pipeline.
        iou_thr: IoU threshold for true-positive matching (default 0.5).
        mode: 'hungarian' (optimal bipartite assignment) or 'greedy' (Round-1 order).

    Unified Empty-Frame Rules (resolving all Round-1 script divergences):
        - Nb == 0 and Nc == 0 -> fidelity = 1.0, fidelity_sym = 1.0, precision = recall = f1 = 1.0
        - One-sided empty (Nb == 0 ^ Nc == 0) -> fidelity = 0.0, fidelity_sym = 0.0, f1 = 0.0
    """
    b_boxes, b_scores, b_cls = base_dets
    c_boxes, c_scores, c_cls = comp_dets
    nb = int(len(b_boxes))
    nc = int(len(c_boxes))

    if nb == 0 and nc == 0:
        return {
            "n_base": 0,
            "n_comp": 0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
            "fidelity": 1.0,
            "fidelity_sym": 1.0,
            "mean_matched_iou": 1.0,
            "mean_conf_delta": 0.0,
        }

    if nb == 0 or nc == 0:
        return {
            "n_base": nb,
            "n_comp": nc,
            "tp": 0,
            "fp": nc,
            "fn": nb,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "fidelity": 0.0,
            "fidelity_sym": 0.0,
            "mean_matched_iou": 0.0,
            "mean_conf_delta": 0.0,
        }

    iou_mat = box_iou_matrix(b_boxes, c_boxes)
    same_cls = (np.asarray(b_cls)[:, None] == np.asarray(c_cls)[None, :])
    valid_iou = np.where(same_cls, iou_mat, 0.0)

    pairs: list[tuple[int, int, float]] = []
    if mode == "hungarian":
        ri, cj = linear_sum_assignment(-valid_iou)
        for i, j in zip(ri, cj):
            v = float(valid_iou[i, j])
            if v >= iou_thr:
                pairs.append((int(i), int(j), v))
    elif mode == "greedy":
        used: set[int] = set()
        for i in range(nb):
            best_v, best_j = 0.0, -1
            for j in range(nc):
                if j in used:
                    continue
                v = float(valid_iou[i, j])
                if v > best_v:
                    best_v, best_j = v, j
            if best_v >= iou_thr and best_j >= 0:
                used.add(best_j)
                pairs.append((i, best_j, best_v))
    else:
        raise ValueError(f"Unknown matching mode '{mode}' (expected 'hungarian' or 'greedy')")

    tp = len(pairs)
    fp = nc - tp
    fn = nb - tp
    precision = tp / float(nc)
    recall = tp / float(nb)
    f1 = (2.0 * tp) / float(nb + nc)

    if tp > 0:
        conf_deltas = [abs(float(b_scores[i]) - float(c_scores[j])) for i, j, _ in pairs]
        mean_conf_delta = float(np.mean(conf_deltas))
        mean_iou = float(np.mean([v for _, _, v in pairs]))
        conf_score = max(0.0, 1.0 - 10.0 * mean_conf_delta)
    else:
        mean_conf_delta = 1.0
        mean_iou = 0.0
        conf_score = 0.0

    count_ratio_recall = min(nc, nb) / float(nb)
    count_ratio_sym = min(nc, nb) / float(max(nc, nb))

    # Recall-based F (Round-1 continuity, with fixed TP==0 conf_score=0.0)
    fidelity = 0.4 * count_ratio_recall + 0.4 * recall + 0.2 * conf_score
    # Symmetric F_sym (penalizes surplus false positives in both count and F1 terms)
    fidelity_sym = 0.4 * count_ratio_sym + 0.4 * f1 + 0.2 * conf_score

    return {
        "n_base": nb,
        "n_comp": nc,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fidelity": float(fidelity),
        "fidelity_sym": float(fidelity_sym),
        "mean_matched_iou": float(mean_iou),
        "mean_conf_delta": float(mean_conf_delta),
    }


def aggregate_detection_metrics(rows: Sequence[dict[str, float | int]]) -> dict[str, Any]:
    """Aggregate per-image metric dicts into dataset-level micro & macro statistics."""
    n = len(rows)
    if n == 0:
        return {"n_images": 0}

    tp_tot = sum(int(r["tp"]) for r in rows)
    fp_tot = sum(int(r["fp"]) for r in rows)
    fn_tot = sum(int(r["fn"]) for r in rows)
    nb_tot = sum(int(r["n_base"]) for r in rows)
    nc_tot = sum(int(r["n_comp"]) for r in rows)

    micro_p = tp_tot / float(tp_tot + fp_tot) if (tp_tot + fp_tot) > 0 else 1.0
    micro_r = tp_tot / float(tp_tot + fn_tot) if (tp_tot + fn_tot) > 0 else 1.0
    micro_f1 = (2.0 * tp_tot) / float(2 * tp_tot + fp_tot + fn_tot) if (2 * tp_tot + fp_tot + fn_tot) > 0 else 1.0

    def _stats(key: str) -> dict[str, float]:
        arr = np.array([float(r[key]) for r in rows], dtype=np.float64)
        mean = float(arr.mean())
        sd = float(arr.std(ddof=1)) if n > 1 else 0.0
        ci95 = float(1.96 * sd / np.sqrt(n)) if n > 1 else 0.0
        return {"mean": mean, "sd": sd, "ci95": ci95, "median": float(np.median(arr))}

    fid_arr = np.array([float(r["fidelity"]) for r in rows], dtype=np.float64)
    fsym_arr = np.array([float(r["fidelity_sym"]) for r in rows], dtype=np.float64)

    return {
        "n_images": n,
        "total_base_dets": nb_tot,
        "total_comp_dets": nc_tot,
        "total_tp": tp_tot,
        "total_fp": fp_tot,
        "total_fn": fn_tot,
        "micro_precision": micro_p,
        "micro_recall": micro_r,
        "micro_f1": micro_f1,
        "fidelity": _stats("fidelity"),
        "fidelity_sym": _stats("fidelity_sym"),
        "mean_matched_iou": _stats("mean_matched_iou"),
        "mean_conf_delta": _stats("mean_conf_delta"),
        "high_fidelity_ge90_frac": float((fid_arr >= 0.90).mean()),
        "high_fidelity_sym_ge90_frac": float((fsym_arr >= 0.90).mean()),
    }


def evaluate_coco_gt(
    coco_gt_path: str | Path,
    predictions: list[dict[str, Any]],
    img_ids: list[int] | None = None,
    per_class: bool = True,
) -> dict[str, Any]:
    """
    Run official pycocotools COCOeval returning AP@50, AP@50:95, AP_S/M/L, and per-class AP.
    Each prediction dict must have keys: image_id, category_id, bbox [x,y,w,h], score.
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO(str(coco_gt_path))
    if not predictions:
        return {"map5095": 0.0, "map50": 0.0, "map75": 0.0, "ap_s": 0.0, "ap_m": 0.0, "ap_l": 0.0, "per_class": {}}

    dt = gt.loadRes(predictions)
    ev = COCOeval(gt, dt, "bbox")
    if img_ids is not None:
        ev.params.imgIds = sorted(set(int(i) for i in img_ids))
    ev.evaluate()
    ev.accumulate()
    ev.summarize()

    out: dict[str, Any] = {
        "map5095": float(ev.stats[0]),
        "map50": float(ev.stats[1]),
        "map75": float(ev.stats[2]),
        "ap_s": float(ev.stats[3]),
        "ap_m": float(ev.stats[4]),
        "ap_l": float(ev.stats[5]),
    }

    if per_class:
        prec = ev.eval["precision"]  # shape: (T, R, K, A, M)
        cat_ids = ev.params.catIds
        cats = {c["id"]: c["name"] for c in gt.loadCats(cat_ids)}
        cls_map: dict[str, dict[str, float]] = {}
        for k_idx, cid in enumerate(cat_ids):
            p5095 = prec[:, :, k_idx, 0, 2]
            p50 = prec[0, :, k_idx, 0, 2]
            v5095 = float(np.mean(p5095[p5095 > -1])) if np.any(p5095 > -1) else float("nan")
            v50 = float(np.mean(p50[p50 > -1])) if np.any(p50 > -1) else float("nan")
            cls_map[cats[cid]] = {"category_id": int(cid), "map50": v50, "map5095": v5095}
        out["per_class"] = cls_map

    return out


# ============================================================================
# 6. Programmatic Hybrid CPU Topology Discovery & Affinity Pinning (Rule 2)
# ============================================================================
class _CPU_SET_INFO(ctypes.Structure):
    _fields_ = [
        ("Id", wintypes.DWORD),
        ("Group", wintypes.WORD),
        ("LogicalProcessorIndex", ctypes.c_ubyte),
        ("CoreIndex", ctypes.c_ubyte),
        ("LastLevelCacheIndex", ctypes.c_ubyte),
        ("NumaNodeIndex", ctypes.c_ubyte),
        ("EfficiencyClass", ctypes.c_ubyte),
        ("AllFlags", ctypes.c_ubyte),
        ("Reserved", wintypes.DWORD),
        ("AllocationTag", ctypes.c_uint64),
    ]


class _SYSTEM_CPU_SET_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("Size", wintypes.DWORD),
        ("Type", wintypes.DWORD),
        ("CpuSet", _CPU_SET_INFO),
    ]


def _parse_linux_cpulist(text: str) -> list[int]:
    cpus: list[int] = []
    for part in text.strip().split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            cpus.extend(range(int(a), int(b) + 1))
        else:
            cpus.append(int(part))
    return sorted(set(cpus))


def discover_cpu_topology() -> dict[str, Any]:
    """
    Programmatically discover hybrid P-core vs E-core physical topology without hardcoding IDs.
      - Windows: Win32 GetSystemCpuSetInformation (HIGHER EfficiencyClass = P-cores!)
      - Linux: /sys/devices/cpu_core/cpus & /sys/devices/cpu_atom/cpus + core_id deduplication.
    """
    if sys.platform == "win32":
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetSystemCpuSetInformation.argtypes = [
            ctypes.c_void_p,
            wintypes.ULONG,
            ctypes.POINTER(wintypes.ULONG),
            wintypes.HANDLE,
            wintypes.ULONG,
        ]
        k32.GetSystemCpuSetInformation.restype = wintypes.BOOL

        req_len = wintypes.ULONG(0)
        k32.GetSystemCpuSetInformation(None, 0, ctypes.byref(req_len), None, 0)
        if req_len.value == 0:
            raise OSError(f"GetSystemCpuSetInformation failed (err={ctypes.get_last_error()})")

        buf = (ctypes.c_ubyte * req_len.value)()
        ok = k32.GetSystemCpuSetInformation(buf, req_len.value, ctypes.byref(req_len), None, 0)
        if not ok:
            raise OSError(f"GetSystemCpuSetInformation read failed (err={ctypes.get_last_error()})")

        entries: list[dict[str, int]] = []
        off = 0
        while off < req_len.value:
            info = _SYSTEM_CPU_SET_INFORMATION.from_buffer(buf, off)
            if info.Size == 0:
                break
            if info.Type == 0:  # CpuSetInformation
                cs = info.CpuSet
                entries.append(
                    {
                        "logical_id": int(cs.LogicalProcessorIndex),
                        "core_index": int(cs.CoreIndex),
                        "efficiency_class": int(cs.EfficiencyClass),
                        "group": int(cs.Group),
                    }
                )
            off += info.Size

        eff_classes = sorted({e["efficiency_class"] for e in entries})
        max_eff = max(eff_classes)

        p_by_core: dict[int, list[int]] = {}
        e_by_core: dict[int, list[int]] = {}
        for e in sorted(entries, key=lambda r: r["logical_id"]):
            target = p_by_core if e["efficiency_class"] == max_eff else e_by_core
            target.setdefault(e["core_index"], []).append(e["logical_id"])

        p_phys = [ids[0] for _, ids in sorted(p_by_core.items())]
        e_phys = [ids[0] for _, ids in sorted(e_by_core.items())]
        return {
            "platform": "win32",
            "is_hybrid": len(eff_classes) > 1,
            "efficiency_classes": eff_classes,
            "p_core_efficiency_class": max_eff,
            "p_core_logical_ids": p_phys,
            "e_core_logical_ids": e_phys,
            "physical_core_logical_ids": p_phys + e_phys,
            "total_logical_cpus": len(entries),
            "raw_entries": entries,
        }

    # Linux sysfs path (Ubuntu Live USB / Raspberry Pi 5)
    sys_cpu = Path("/sys/devices/system/cpu")
    cpu_dirs = sorted(
        [p for p in sys_cpu.glob("cpu[0-9]*") if (p / "topology/core_id").exists()],
        key=lambda p: int(p.name[3:]),
    )
    p_set: set[int] | None = None
    atom_path = Path("/sys/devices/cpu_atom/cpus")
    core_path = Path("/sys/devices/cpu_core/cpus")
    if core_path.exists() and atom_path.exists():
        p_set = set(_parse_linux_cpulist(core_path.read_text()))
    else:
        # Fallback for Intel hybrid CPUs if cpu_core PMU sysfs is hidden: max frequency split
        freqs: dict[int, int] = {}
        for d in cpu_dirs:
            fp = d / "cpufreq/cpuinfo_max_freq"
            if fp.exists():
                try:
                    freqs[int(d.name[3:])] = int(fp.read_text().strip())
                except Exception:
                    pass
        if freqs and len(set(freqs.values())) > 1:
            max_f = max(freqs.values())
            p_set = {lid for lid, f in freqs.items() if f == max_f}

    p_by_core: dict[tuple[int, int], list[int]] = {}
    e_by_core: dict[tuple[int, int], list[int]] = {}
    for d in cpu_dirs:
        lid = int(d.name[3:])
        pkg = int((d / "topology/physical_package_id").read_text().strip())
        cid = int((d / "topology/core_id").read_text().strip())
        if p_set is not None:
            is_p = lid in p_set
        else:
            is_p = True  # homogeneous CPU (e.g., Pi 5 Cortex-A76)
        (p_by_core if is_p else e_by_core).setdefault((pkg, cid), []).append(lid)

    p_phys = [ids[0] for _, ids in sorted(p_by_core.items())]
    e_phys = [ids[0] for _, ids in sorted(e_by_core.items())]
    return {
        "platform": sys.platform,
        "is_hybrid": len(e_phys) > 0,
        "p_core_logical_ids": p_phys,
        "e_core_logical_ids": e_phys,
        "physical_core_logical_ids": p_phys + e_phys,
        "total_logical_cpus": len(cpu_dirs),
    }


def pin_process_to_cpus(cpu_ids: Sequence[int]) -> None:
    """Bind current process strictly to the specified logical CPU IDs."""
    ids = [int(c) for c in cpu_ids]
    if not ids:
        raise ValueError("cpu_ids must be non-empty")
    if sys.platform == "win32":
        mask = 0
        for cid in ids:
            mask |= 1 << cid
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
        k32.SetProcessAffinityMask.restype = wintypes.BOOL
        ok = k32.SetProcessAffinityMask(k32.GetCurrentProcess(), mask)
        if not ok:
            raise OSError(f"SetProcessAffinityMask(0x{mask:X}) failed (err={ctypes.get_last_error()})")
    else:
        os.sched_setaffinity(0, set(ids))
