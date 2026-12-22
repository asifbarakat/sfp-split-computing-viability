#!/usr/bin/env python3
"""
b0_verify_models.py — B0 Programmatic Model Graph, Parameter Split & Wire-Geometry Verification
===============================================================================================
Obeys AGENTS.md Rules 3, 4, and 7:
  - ZERO hardcoded layer indices or assumed KiB constants.
  - Programmatically traces cutsets, backbone outputs, Edge vs. Server parameter counts,
    internal transform resizers (native vs. controlled 640), hooked tensor shapes,
    exact strides, and real serialized SFP2 wire sizes (Dense-INT8, 6bPC-zstd, 6bPC-Pack, 6bPC-LZMA)
    on real test_image.jpg (and canonical square inputs).
  - Saves complete verified audit to pi5_results/b0_model_geometry.json.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torchvision.models.detection as tv_det
from ultralytics import YOLO

import eval_core as ec

REPO = Path(__file__).resolve().parent
OUT_PATH = REPO / "pi5_results" / "b0_model_geometry.json"


def _measure_wire_modes(
    tensors: dict[int, torch.Tensor],
    orig_h: int,
    orig_w: int,
    pad_h: int,
    pad_w: int,
    tau: float = 0.05,
) -> dict[str, Any]:
    """Compress tensors with Rule-3 nudged quant and measure real SFP2 wire KiB."""
    dense_elems = sum(int(t.numel()) for t in tensors.values())

    # 1. SFP-Dense-INT8 (tau=0.05, 8-bit per-tensor, none)
    c_dense = {lid: ec.compress_sfp_tensor(t, tau=tau, bits=8, per_channel=False) for lid, t in tensors.items()}
    _, bd_dense = ec.serialize_sfp_packet(
        c_dense, orig_h, orig_w, pad_h, pad_w, bits=8, per_channel=False, codec="none", bitpack=False
    )

    # 2. SFP-6bPC-zstd (tau=0.05, 6-bit per-channel, zstd-3)
    c_6b = {lid: ec.compress_sfp_tensor(t, tau=tau, bits=6, per_channel=True) for lid, t in tensors.items()}
    _, bd_zstd = ec.serialize_sfp_packet(
        c_6b, orig_h, orig_w, pad_h, pad_w, bits=6, per_channel=True, codec="zstd", bitpack=False, zstd_level=3
    )

    # 3. SFP-6bPC-Pack (tau=0.05, 6-bit per-channel, tight bit-packed)
    _, bd_pack = ec.serialize_sfp_packet(
        c_6b, orig_h, orig_w, pad_h, pad_w, bits=6, per_channel=True, codec="none", bitpack=True
    )

    # 4. SFP-6bPC-LZMA (tau=0.05, 6-bit per-channel, LZMA)
    _, bd_lzma = ec.serialize_sfp_packet(
        c_6b, orig_h, orig_w, pad_h, pad_w, bits=6, per_channel=True, codec="lzma", bitpack=False
    )

    avg_sparsity = float(
        sum(c_dense[lid]["sparsity_frac"] * tensors[lid].numel() for lid in tensors) / max(1, dense_elems)
    )
    return {
        "dense_raw_elems": dense_elems,
        "analytic_int8_kib": round(dense_elems / 1024.0, 2),
        "sfp_dense_int8_wire_kib": round(bd_dense["total_bytes"] / 1024.0, 2),
        "sfp_6bpc_zstd_wire_kib": round(bd_zstd["total_bytes"] / 1024.0, 2),
        "sfp_6bpc_pack_wire_kib": round(bd_pack["total_bytes"] / 1024.0, 2),
        "sfp_6bpc_lzma_wire_kib": round(bd_lzma["total_bytes"] / 1024.0, 2),
        "sfp_6bpc_hdr_meta_bytes": int(bd_zstd["header_bytes"] + bd_zstd["metadata_bytes"]),
        "sparsity_tau005_pct": round(avg_sparsity * 100.0, 2),
    }


def _describe_tensors(tensors: dict[int, torch.Tensor], in_h: int, in_w: int) -> list[dict[str, Any]]:
    rows = []
    for lid in sorted(tensors.keys()):
        t = tensors[lid]
        _, c, h, w = t.shape
        rows.append(
            {
                "layer_id": lid,
                "shape": [int(c), int(h), int(w)],
                "stride_h": round(in_h / float(h), 2),
                "stride_w": round(in_w / float(w), 2),
                "dense_kib": round((c * h * w) / 1024.0, 2),
            }
        )
    return rows


def verify_ultralytics(
    label: str,
    weights: str,
    img_bgr: np.ndarray,
    split_after: int | None = None,
) -> dict[str, Any]:
    print(f"  [YOLO] Verifying {label} ({weights}, split_after={split_after})...")
    y_model = YOLO(str(REPO / weights))
    net = y_model.model.to("cpu").eval()
    info = ec.discover_ultralytics_split(net, split_after=split_after)

    # Canonical square 640x640
    lb_sq, meta_sq = ec.letterbox_image(img_bgr, new_shape=640, stride=32, auto=False)
    x_sq = ec.bgr_to_model_tensor(lb_sq, device="cpu")
    bb_sq = ec.run_ultralytics_backbone(net, x_sq, info)
    wire_sq = _measure_wire_modes(bb_sq, meta_sq["orig_h"], meta_sq["orig_w"], meta_sq["pad_h"], meta_sq["pad_w"])

    # Standard Ultralytics rectangular LetterBox (auto=True)
    lb_rect, meta_rect = ec.letterbox_image(img_bgr, new_shape=640, stride=32, auto=True)
    x_rect = ec.bgr_to_model_tensor(lb_rect, device="cpu")
    bb_rect = ec.run_ultralytics_backbone(net, x_rect, info)
    wire_rect = _measure_wire_modes(
        bb_rect, meta_rect["orig_h"], meta_rect["orig_w"], meta_rect["pad_h"], meta_rect["pad_w"]
    )

    # Verify full vs SFP-6bPC-zstd detection sanity on canonical 640x640
    f_dets = ec.run_ultralytics_full(
        net, x_sq, conf=0.25, iou=0.7, orig_shape=(meta_sq["orig_h"], meta_sq["orig_w"]), pad_hw=(meta_sq["pad_h"], meta_sq["pad_w"])
    )
    comp_6b = {lid: ec.compress_sfp_tensor(t, tau=0.05, bits=6, per_channel=True)["deq"] for lid, t in bb_sq.items()}
    s_dets = ec.run_ultralytics_neckhead(
        net, comp_6b, info, conf=0.25, iou=0.7, orig_shape=(meta_sq["orig_h"], meta_sq["orig_w"]), pad_hw=(meta_sq["pad_h"], meta_sq["pad_w"])
    )
    m = ec.compute_detection_metrics(f_dets, s_dets)

    return {
        "name": label,
        "family": "YOLO (Ultralytics)",
        "weights": weights,
        "split_layers": info["split_layers"],
        "split_layer_types": info["split_layer_types"],
        "backbone_last": info["backbone_last"],
        "end2end": info["end2end"],
        "edge_params": info["edge_params"],
        "server_params": info["server_params"],
        "total_params": info["total_params"],
        "edge_param_pct": round(100.0 * info["edge_params"] / info["total_params"], 2),
        "canonical_640": {
            "input_hw": [meta_sq["lb_h"], meta_sq["lb_w"]],
            "tensors": _describe_tensors(bb_sq, meta_sq["lb_h"], meta_sq["lb_w"]),
            **wire_sq,
            "sanity_base_dets": int(len(f_dets[0])),
            "sanity_sfp6b_dets": int(len(s_dets[0])),
            "sanity_sfp6b_fsym_pct": round(m["fidelity_sym"] * 100.0, 2),
        },
        "letterbox_auto": {
            "input_hw": [meta_rect["lb_h"], meta_rect["lb_w"]],
            "tensors": _describe_tensors(bb_rect, meta_rect["lb_h"], meta_rect["lb_w"]),
            **wire_rect,
        },
    }


def verify_efficientdet_d0(img_bgr: np.ndarray) -> dict[str, Any]:
    print("  [EffDet] Verifying EfficientDet-D0 (native 512x512 vs controlled 640x640)...")
    from effdet import create_model

    IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
    IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)

    res_modes: dict[str, Any] = {}
    edge_params = server_params = total_params = 0

    for mode_key, sz in [("native_512", 512), ("controlled_640", 640)]:
        try:
            bench = create_model(
                "tf_efficientdet_d0",
                bench_task="predict",
                pretrained=True,
                image_size=(sz, sz),
            ).to("cpu").eval()
            ed = bench.model
            edge_params = sum(p.numel() for p in ed.backbone.parameters())
            total_params = sum(p.numel() for p in ed.parameters())
            server_params = total_params - edge_params

            lb, meta = ec.letterbox_image(img_bgr, new_shape=sz, stride=128 if sz == 512 else 128, auto=False)
            x_raw = ec.bgr_to_model_tensor(lb, device="cpu")
            x_norm = (x_raw - IMAGENET_MEAN) / IMAGENET_STD

            captured: dict[int, torch.Tensor] = {}
            state = {"inject": False, "deq": {}}

            def bb_hook(mod, inp, out):
                # ed.backbone returns list of 3 tensors [P3, P4, P5]
                if not state["inject"]:
                    for i, t in enumerate(out):
                        captured[i] = t.detach().clone()
                    return out
                return [state["deq"][i] for i in range(len(out))]

            h = ed.backbone.register_forward_hook(bb_hook)
            try:
                with torch.no_grad():
                    out_base = bench(x_norm)[0].cpu().numpy()  # [N, 6]: x1, y1, x2, y2, score, cls
                wire = _measure_wire_modes(captured, meta["orig_h"], meta["orig_w"], meta["pad_h"], meta["pad_w"])
                state["deq"] = {
                    i: ec.compress_sfp_tensor(t, tau=0.05, bits=6, per_channel=True)["deq"]
                    for i, t in captured.items()
                }
                state["inject"] = True
                with torch.no_grad():
                    out_sfp = bench(x_norm)[0].cpu().numpy()
            finally:
                h.remove()

            def _parse_ed(arr: np.ndarray, conf: float = 0.25):
                keep = arr[:, 4] >= conf
                a = arr[keep]
                return a[:, :4].astype(np.float32), a[:, 4].astype(np.float32), a[:, 5].astype(np.int64)

            b_dets = _parse_ed(out_base)
            s_dets = _parse_ed(out_sfp)
            m = ec.compute_detection_metrics(b_dets, s_dets)

            res_modes[mode_key] = {
                "status": "ok",
                "input_hw": [meta["lb_h"], meta["lb_w"]],
                "backbone_feature_channels": list(ed.backbone.feature_info.channels()),
                "tensors": _describe_tensors(captured, meta["lb_h"], meta["lb_w"]),
                **wire,
                "sanity_base_dets": int(len(b_dets[0])),
                "sanity_sfp6b_dets": int(len(s_dets[0])),
                "sanity_sfp6b_fsym_pct": round(m["fidelity_sym"] * 100.0, 2),
            }
        except Exception as exc:
            res_modes[mode_key] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    return {
        "name": "EfficientDet-D0",
        "family": "EfficientNet-B0 + BiFPN (effdet)",
        "split_layers": ["P3(s8)", "P4(s16)", "P5(s32)"],
        "edge_params": int(edge_params),
        "server_params": int(server_params),
        "total_params": int(total_params),
        "edge_param_pct": round(100.0 * edge_params / max(1, total_params), 2),
        **res_modes,
    }


def verify_torchvision(
    label: str,
    ctor_name: str,
    img_bgr: np.ndarray,
    test_controlled_640: bool = True,
) -> dict[str, Any]:
    print(f"  [Torchvision] Verifying {label} ({ctor_name})...")
    model = getattr(tv_det, ctor_name)(weights="DEFAULT").to("cpu").eval()
    edge_params = sum(p.numel() for p in model.backbone.body.parameters())
    total_params = sum(p.numel() for p in model.parameters())
    server_params = total_params - edge_params
    return_layers = dict(getattr(model.backbone.body, "return_layers", {}))
    orig_min_size = tuple(model.transform.min_size)
    orig_max_size = int(model.transform.max_size)

    def _run_one(img_rgb_u8: np.ndarray, pad_h: int, pad_w: int, override_size: int | None):
        if override_size is not None:
            model.transform.min_size = (override_size,)
            model.transform.max_size = override_size
        else:
            model.transform.min_size = orig_min_size
            model.transform.max_size = orig_max_size

        x = torch.from_numpy(np.ascontiguousarray(img_rgb_u8.transpose(2, 0, 1))).float().div_(255.0)
        captured: dict[int, torch.Tensor] = {}
        key_order: list[str] = []
        resized_hw = [0, 0]
        state = {"inject": False, "deq": {}}

        def t_hook(mod, inp, out):
            # GeneralizedRCNNTransform returns (ImageList, targets)
            il = out[0]
            resized_hw[0], resized_hw[1] = int(il.tensors.shape[-2]), int(il.tensors.shape[-1])

        def b_hook(mod, inp, out):
            if not state["inject"]:
                key_order.clear()
                for idx, (k, v) in enumerate(out.items()):
                    key_order.append(str(k))
                    captured[idx] = v.detach().clone()
                return out
            new_out = type(out)()
            for idx, k in enumerate(key_order):
                new_out[k] = state["deq"][idx]
            return new_out

        h1 = model.transform.register_forward_hook(t_hook)
        h2 = model.backbone.body.register_forward_hook(b_hook)
        try:
            with torch.no_grad():
                o_base = model([x])[0]
            wire = _measure_wire_modes(captured, img_bgr.shape[0], img_bgr.shape[1], pad_h, pad_w)
            state["deq"] = {
                idx: ec.compress_sfp_tensor(t, tau=0.05, bits=6, per_channel=True)["deq"]
                for idx, t in captured.items()
            }
            state["inject"] = True
            with torch.no_grad():
                o_sfp = model([x])[0]
        finally:
            h1.remove()
            h2.remove()
            model.transform.min_size = orig_min_size
            model.transform.max_size = orig_max_size

        def _parse_tv(o, conf: float = 0.25):
            keep = o["scores"] >= conf
            return (
                o["boxes"][keep].cpu().numpy().astype(np.float32),
                o["scores"][keep].cpu().numpy().astype(np.float32),
                o["labels"][keep].cpu().numpy().astype(np.int64),
            )

        b_dets = _parse_tv(o_base)
        s_dets = _parse_tv(o_sfp)
        m = ec.compute_detection_metrics(b_dets, s_dets)
        return {
            "transform_min_size": list(model.transform.min_size) if override_size is None else [override_size],
            "transform_max_size": orig_max_size if override_size is None else override_size,
            "actual_transformed_hw": list(resized_hw),
            "backbone_return_keys": list(key_order),
            "tensors": _describe_tensors(captured, resized_hw[0], resized_hw[1]),
            **wire,
            "sanity_base_dets": int(len(b_dets[0])),
            "sanity_sfp6b_dets": int(len(s_dets[0])),
            "sanity_sfp6b_fsym_pct": round(m["fidelity_sym"] * 100.0, 2),
        }

    img_rgb = img_bgr[..., ::-1].copy()
    native_res = _run_one(img_rgb, pad_h=0, pad_w=0, override_size=None)

    entry: dict[str, Any] = {
        "name": label,
        "family": "Torchvision FPN",
        "ctor": ctor_name,
        "backbone_return_layers": return_layers,
        "n_split_levels": len(return_layers),
        "default_min_size": list(orig_min_size),
        "default_max_size": orig_max_size,
        "edge_params": int(edge_params),
        "server_params": int(server_params),
        "total_params": int(total_params),
        "edge_param_pct": round(100.0 * edge_params / total_params, 2),
        "native_transform": native_res,
    }

    if test_controlled_640:
        lb_sq, meta_sq = ec.letterbox_image(img_bgr, new_shape=640, stride=32, auto=False)
        entry["controlled_640_square"] = _run_one(
            lb_sq[..., ::-1].copy(), pad_h=meta_sq["pad_h"], pad_w=meta_sq["pad_w"], override_size=640
        )

    return entry


def main() -> None:
    img_path = REPO / "test_image.jpg"
    img_bgr = cv2.imread(str(img_path))
    assert img_bgr is not None, f"Missing {img_path}"
    print(f"B0 Programmatic Model Verification on {img_path.name} ({img_bgr.shape[1]}x{img_bgr.shape[0]})")
    print("=" * 84)

    results: list[dict[str, Any]] = []

    # 1. Ultralytics YOLO detectors (including both YOLOv5nu cut options!)
    results.append(verify_ultralytics("YOLOv8n", "yolov8n.pt", img_bgr))
    results.append(verify_ultralytics("YOLOv5nu (pre-Upsample [4,6,10])", "yolov5nu.pt", img_bgr, split_after=None))
    results.append(verify_ultralytics("YOLOv5nu (post-SPPF [4,6,9])", "yolov5nu.pt", img_bgr, split_after=9))
    results.append(verify_ultralytics("YOLO11n", "yolo11n.pt", img_bgr))
    results.append(verify_ultralytics("YOLO26n", "yolo26n.pt", img_bgr))

    # 2. EfficientDet-D0 (native 512 vs controlled 640)
    results.append(verify_efficientdet_d0(img_bgr))

    # 3. Torchvision MobileNetV3-FPN (native 800, _320_fpn, controlled 640) + Heavy Controls
    results.append(verify_torchvision("Faster R-CNN-MobileNetV3-Large-FPN", "fasterrcnn_mobilenet_v3_large_fpn", img_bgr, True))
    results.append(verify_torchvision("Faster R-CNN-MobileNetV3-Large-320-FPN", "fasterrcnn_mobilenet_v3_large_320_fpn", img_bgr, False))
    results.append(verify_torchvision("RetinaNet-R50-FPN", "retinanet_resnet50_fpn", img_bgr, True))
    results.append(verify_torchvision("Faster R-CNN-R50-FPN", "fasterrcnn_resnet50_fpn", img_bgr, True))

    payload = {
        "probe_image": img_path.name,
        "probe_image_hw": [int(img_bgr.shape[0]), int(img_bgr.shape[1])],
        "models": results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n" + "=" * 108)
    print(f"{'Model':<38s} | {'Edge/Tot Params':<16s} | {'Mode':<14s} | {'Dense':>8s} | {'6b-zstd':>8s} | {'6b-Pack':>8s} | {'F_sym':>6s}")
    print("-" * 108)
    for r in results:
        p_str = f"{r['edge_params']/1e6:.2f}M/{r['total_params']/1e6:.2f}M"
        for mkey in ("canonical_640", "native_512", "controlled_640", "native_transform", "controlled_640_square"):
            if mkey not in r:
                continue
            md = r[mkey]
            if md.get("status") == "error":
                print(f"{r['name']:<38s} | {p_str:<16s} | {mkey:<14s} | ERROR: {md['error']}")
                continue
            print(
                f"{r['name']:<38s} | {p_str:<16s} | {mkey:<14s} | "
                f"{md['sfp_dense_int8_wire_kib']:>6.1f} K | "
                f"{md['sfp_6bpc_zstd_wire_kib']:>6.1f} K | "
                f"{md['sfp_6bpc_pack_wire_kib']:>6.1f} K | "
                f"{md['sanity_sfp6b_fsym_pct']:>5.1f}%"
            )
    print("=" * 108)
    print(f"[saved] {OUT_PATH}")


if __name__ == "__main__":
    main()
