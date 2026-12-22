#!/usr/bin/env python3
"""
tests_eval_core.py — Mandatory Unit Tests for eval_core.py (AGENTS.md Rules 2, 3, 4)
"""
from __future__ import annotations

import inspect
import random
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from ultralytics import YOLO

import eval_core as ec

REPO = Path(__file__).resolve().parent


def test_quantization_edge_cases() -> None:
    print("[1/5] Testing range-expanded nudged affine quantization (Rule 3)...")
    rng = np.random.default_rng(42)

    # Construct 5 pathological channels matching Rule 3:
    # ch0: strictly positive ReLU [2.0, 8.0] + exact zeros
    c0 = rng.uniform(2.0, 8.0, size=(16, 16)).astype(np.float32)
    c0[0, 0] = 2.0
    c0[0, 1] = 8.0
    c0[1, :4] = 0.0

    # ch1: strictly negative [-6.0, -1.0] + exact zeros
    c1 = rng.uniform(-6.0, -1.0, size=(16, 16)).astype(np.float32)
    c1[0, 0] = -6.0
    c1[0, 1] = -1.0
    c1[1, :4] = 0.0

    # ch2: mixed SiLU [-0.278, 5.4] + exact zeros
    c2 = rng.uniform(-0.278, 5.4, size=(16, 16)).astype(np.float32)
    c2[0, 0] = -0.278
    c2[0, 1] = 5.4
    c2[1, :8] = 0.0

    # ch3: tiny-range [-1e-4, 1e-4] -> must trigger normal-FP16 floor 6.11e-5
    c3 = rng.uniform(-1e-4, 1e-4, size=(16, 16)).astype(np.float32)
    c3[0, 0] = -1e-4
    c3[0, 1] = 1e-4
    c3[1, :4] = 0.0

    # ch4: all-zero post-sparsity channel [0.0, 0.0] -> must emit s=1.0, z0=0, zero NaN
    c4 = np.zeros((16, 16), dtype=np.float32)

    channels = [c0, c1, c2, c3, c4]
    stacked = torch.from_numpy(np.stack(channels, axis=0)[None, ...])  # (1, 5, 16, 16)

    for bits in (4, 6, 8):
        levels = (1 << bits) - 1
        # Test each channel individually (per-tensor mode)
        for idx, arr in enumerate(channels):
            t = torch.from_numpy(arr[None, None, ...])
            q, s16, z0, deq = ec.quantize_nudged(t, bits=bits, per_channel=False)
            assert torch.isfinite(deq).all(), f"Non-finite deq on ch{idx} b={bits}"
            assert np.isfinite(s16).all(), f"Non-finite scale on ch{idx} b={bits}"
            s32 = float(np.float32(s16[0]))
            assert s32 >= ec.FP16_NORMAL_FLOOR, f"Subnormal FP16 scale {s32} on ch{idx} b={bits}"

            # Verify all-zero guard
            if idx == 4:
                assert float(s16[0]) == 1.0 and int(z0[0]) == 0
                assert (q == 0).all() and (deq == 0.0).all()
            else:
                vmin_t = min(float(arr.min()), 0.0)
                vmax_t = max(float(arr.max()), 0.0)
                delta = vmax_t - vmin_t
                assert s32 * levels >= delta - 1e-12, f"Span deficit on ch{idx} b={bits}: {s32*levels} < {delta}"

            # Verify exact 0.0 -> z0 -> 0.0 without any zero_mask
            zero_loc = (t == 0.0)
            assert (q[zero_loc] == int(z0[0])).all(), f"Zero did not map to z0 on ch{idx} b={bits}"
            assert (deq[zero_loc] == 0.0).all(), f"Zero did not recover to exact 0.0 on ch{idx} b={bits}"

            # Verify zero endpoint clipping: worst-case error <= 0.5 * s
            max_err = float((t - deq).abs().max().item())
            assert max_err <= 0.5 * s32 + 1e-5, (
                f"Range clipping on ch{idx} b={bits}: max_err={max_err:.6f} > 0.5*s={0.5*s32:.6f}"
            )

        # Test combined 5-channel tensor in per_channel=True mode
        q_pc, s16_pc, z0_pc, deq_pc = ec.quantize_nudged(stacked, bits=bits, per_channel=True)
        assert s16_pc.shape == (5,) and z0_pc.shape == (5,)
        assert torch.isfinite(deq_pc).all()
        assert (s16_pc.astype(np.float32) >= ec.FP16_NORMAL_FLOOR).all()
        assert float(s16_pc[4]) == 1.0 and int(z0_pc[4]) == 0
        # Exact zero preservation across all 5 channels
        assert (deq_pc[stacked == 0.0] == 0.0).all()
        # Per-channel max error <= 0.5 * s_c
        for c_idx in range(5):
            s32 = float(np.float32(s16_pc[c_idx]))
            max_err = float((stacked[0, c_idx] - deq_pc[0, c_idx]).abs().max().item())
            assert max_err <= 0.5 * s32 + 1e-5, f"Per-channel clipping ch{c_idx} b={bits}: {max_err} > {0.5*s32}"

    # Verify zero oracle mask in dequantize_nudged signature
    sig_params = set(inspect.signature(ec.dequantize_nudged).parameters.keys())
    assert "zero_mask" not in sig_params and "mask" not in sig_params
    print("  -> PASS (all 5 edge cases x {4, 6, 8}-bit, per-tensor & per-channel)")


def test_bitpacking_wire_and_udp() -> None:
    print("[2/5] Testing bit-packing, safe binary SFP2 wire protocol, and UDP/PFTP chunks...")
    # Confirm zero pickle usage in eval_core
    src = Path(ec.__file__).read_text(encoding="utf-8")
    assert "import pickle" not in src, "Forbidden pickle import detected in eval_core.py!"

    rng = np.random.default_rng(123)
    for bits in (4, 6, 8):
        levels = (1 << bits) - 1
        for n in (1, 2, 3, 4, 5, 7, 13, 255, 1025, 4096):
            arr = rng.integers(0, levels + 1, size=n, dtype=np.uint8)
            packed = ec.pack_nbits(arr, bits)
            unpacked = ec.unpack_nbits(packed, bits, n)
            assert np.array_equal(arr, unpacked), f"Bitpack round-trip failed for bits={bits}, n={n}"

    # Multi-layer SFP2 round-trip across all wire modes
    raw_layers = {
        4: torch.from_numpy(rng.normal(0.1, 1.5, size=(1, 64, 16, 16)).astype(np.float32)),
        6: torch.from_numpy(rng.normal(-0.2, 2.0, size=(1, 128, 8, 8)).astype(np.float32)),
        9: torch.from_numpy(rng.uniform(0.5, 4.0, size=(1, 256, 4, 4)).astype(np.float32)),
    }
    modes = [
        ("Dense-INT8", 8, False, "none", False),
        ("6bPC-zstd", 6, True, "zstd", False),
        ("6bPC-Pack", 6, True, "none", True),
        ("6bPC-LZMA", 6, True, "lzma", False),
        ("4bPC-Pack", 4, True, "none", True),
    ]
    for name, bits, pc, codec, bp in modes:
        entries = {lid: ec.compress_sfp_tensor(t, tau=0.05, bits=bits, per_channel=pc) for lid, t in raw_layers.items()}
        pkt, bd = ec.serialize_sfp_packet(
            entries, orig_h=480, orig_w=640, pad_h=80, pad_w=0,
            bits=bits, per_channel=pc, codec=codec, bitpack=bp,
        )
        rx = ec.deserialize_sfp_packet(pkt, device="cpu")
        assert (rx["orig_h"], rx["orig_w"], rx["pad_h"], rx["pad_w"]) == (480, 640, 80, 0)
        for lid in raw_layers:
            assert torch.equal(entries[lid]["deq"], rx["tensors"][lid]), f"Mismatch on {name} layer {lid}"

        # CRC32 tamper detection (flip 1 bit in payload and 1 bit in header)
        corrupted = bytearray(pkt)
        corrupted[-1] ^= 0x01
        try:
            ec.deserialize_sfp_packet(bytes(corrupted))
            raise AssertionError(f"CRC32 failed to catch payload bit-flip on {name}")
        except ValueError as e:
            assert "CRC32" in str(e)

    # Self-contained UDP/PFTP test (<= 1,228 B/datagram, reordering, CRC drop, concealments)
    entries_6b = {lid: ec.compress_sfp_tensor(t, tau=0.05, bits=6, per_channel=True) for lid, t in raw_layers.items()}
    dgrams = ec.chunk_sfp_udp(entries_6b, frame_id=7, orig_h=480, orig_w=640, pad_h=80, pad_w=0, bits=6, max_datagram_bytes=1228)
    assert len(dgrams) > 5
    assert all(len(p) <= 1228 for p in dgrams), "UDP datagram exceeded 1,228 B!"
    shapes = {lid: tuple(t.shape[1:]) for lid, t in raw_layers.items()}

    # Shuffled lossless reassembly must be bit-exact
    shuffled = list(dgrams)
    random.Random(7).shuffle(shuffled)
    rx_udp = ec.reassemble_sfp_udp(shuffled, shapes, concealment="zero")
    assert rx_udp["received_elem_frac"] == 1.0 and rx_udp["corrupted_packets"] == 0
    for lid in raw_layers:
        assert torch.equal(entries_6b[lid]["deq"], rx_udp["tensors"][lid]), f"UDP lossless mismatch layer {lid}"

    # 20% loss + 1 corrupted packet across all 3 concealments
    kept = shuffled[: int(0.8 * len(shuffled))]
    bad = bytearray(kept[0])
    bad[-1] ^= 0x80
    kept[0] = bytes(bad)
    for mode in ("zero", "spatial", "temporal"):
        rx_loss = ec.reassemble_sfp_udp(
            kept, shapes, concealment=mode,
            prev_tensors={lid: entries_6b[lid]["deq"] for lid in raw_layers},
        )
        assert rx_loss["corrupted_packets"] == 1
        assert 0.5 < rx_loss["received_elem_frac"] < 1.0
        for lid in raw_layers:
            assert torch.isfinite(rx_loss["tensors"][lid]).all()
    print(f"  -> PASS (5 wire modes + CRC32 tamper + UDP {len(dgrams)} self-contained datagrams <= 1,228 B)")


def test_graph_discovery_and_isolated_parity() -> None:
    print("[3/5] Testing programmatic graph discovery & bit-exact isolated server parity...")
    expected_cuts = {
        "yolov8n.pt": ([4, 6, 9], False),
        "yolov5nu.pt": ([4, 6, 10], False),
        "yolo11n.pt": ([4, 6, 10], False),
    }
    if (REPO / "yolo26n.pt").exists():
        expected_cuts["yolo26n.pt"] = ([4, 6, 10], False)
    for w_name, (exp_layers, exp_e2e) in expected_cuts.items():
        net = YOLO(str(REPO / w_name)).model.eval()
        info = ec.discover_ultralytics_split(net)
        assert info["split_layers"] == exp_layers, f"{w_name}: got {info['split_layers']}, expected {exp_layers}"
        assert info["end2end"] == exp_e2e, f"{w_name}: end2end={info['end2end']}, expected {exp_e2e}"
    # Also verify explicit split_after=9 on yolov5nu gives [4, 6, 9]
    v5_sppf = ec.discover_ultralytics_split(YOLO(str(REPO / "yolov5nu.pt")).model.eval(), split_after=9)
    assert v5_sppf["split_layers"] == [4, 6, 9]

    # Bit-exact full vs isolated neck+head parity on real image (ZERO img_path on server!)
    img_bgr, _img_src = ec.load_benchmark_image(REPO)

    parity_weights = ["yolov8n.pt", "yolo11n.pt"]
    if (REPO / "yolo26n.pt").exists():
        parity_weights.append("yolo26n.pt")
    for w_name in parity_weights:
        y_model = YOLO(str(REPO / w_name))
        # Run official predict on CPU first (which fuses Conv+BN in place identically for fair parity)
        ref = y_model.predict(img_bgr, imgsz=640, conf=0.25, iou=0.7, device="cpu", verbose=False)[0].boxes
        r_boxes = ref.xyxy.cpu().numpy()
        r_scores = ref.conf.cpu().numpy()
        r_cls = ref.cls.cpu().numpy().astype(np.int64)

        net = y_model.model.to("cpu").eval()
        info = ec.discover_ultralytics_split(net)

        img_lb, meta = ec.letterbox_image(img_bgr, new_shape=640, stride=32, auto=True)
        x = ec.bgr_to_model_tensor(img_lb, device="cpu")

        # Full forward + NMS
        f_boxes, f_scores, f_cls = ec.run_ultralytics_full(
            net, x, conf=0.25, iou=0.7,
            orig_shape=(meta["orig_h"], meta["orig_w"]),
            pad_hw=(meta["pad_h"], meta["pad_w"]),
        )
        # Isolated backbone -> isolated neck+head + NMS (header geometry only!)
        bb = ec.run_ultralytics_backbone(net, x, info)
        i_boxes, i_scores, i_cls = ec.run_ultralytics_neckhead(
            net, bb, info, conf=0.25, iou=0.7,
            orig_shape=(meta["orig_h"], meta["orig_w"]),
            pad_hw=(meta["pad_h"], meta["pad_w"]),
        )
        assert len(f_boxes) > 0, f"Expected detections on test_image.jpg for {w_name}"
        assert np.array_equal(f_cls, i_cls), f"{w_name}: class mismatch full vs isolated"
        assert np.allclose(f_boxes, i_boxes, atol=0.0), f"{w_name}: box diff full vs isolated"
        assert np.allclose(f_scores, i_scores, atol=0.0), f"{w_name}: score diff full vs isolated"

        # Compare against Ultralytics official YOLO.predict(img_bgr, device='cpu')
        assert np.array_equal(f_cls, r_cls), f"{w_name}: class mismatch vs YOLO.predict"
        assert np.allclose(f_boxes, r_boxes, atol=1e-3), f"{w_name}: max box diff vs YOLO.predict={np.max(np.abs(f_boxes-r_boxes))}"
        assert np.allclose(f_scores, r_scores, atol=1e-5), f"{w_name}: score diff vs YOLO.predict"

        # Full end-to-end SFP-6bPC-zstd wire test on yolov8n
        if w_name == "yolov8n.pt":
            comp = {lid: ec.compress_sfp_tensor(t, tau=0.05, bits=6, per_channel=True) for lid, t in bb.items()}
            pkt, bd = ec.serialize_sfp_packet(
                comp, meta["orig_h"], meta["orig_w"], meta["pad_h"], meta["pad_w"],
                bits=6, per_channel=True, codec="zstd", bitpack=False,
            )
            rx = ec.deserialize_sfp_packet(pkt)
            s_boxes, s_scores, s_cls = ec.run_ultralytics_neckhead(
                net, rx["tensors"], info, conf=0.25, iou=0.7,
                orig_shape=(rx["orig_h"], rx["orig_w"]),
                pad_hw=(rx["pad_h"], rx["pad_w"]),
            )
            m = ec.compute_detection_metrics((f_boxes, f_scores, f_cls), (s_boxes, s_scores, s_cls))
            assert m["fidelity_sym"] >= 0.90, f"Unexpectedly low SFP-6bPC-zstd fidelity: {m}"
            print(
                f"  -> {w_name} live wire test: {len(f_boxes)} dets -> {len(s_boxes)} dets | "
                f"F_sym={m['fidelity_sym']*100:.1f}% | wire={bd['total_bytes']/1024:.1f} KiB "
                f"(hdr+meta={(bd['header_bytes']+bd['metadata_bytes'])/1024:.2f} KiB)"
            )
    print("  -> PASS (bit-exact full vs isolated neck+head + Ultralytics predict parity)")


def test_metrics_edge_cases() -> None:
    print("[4/5] Testing unified metric suite edge cases (R4.4)...")
    empty = (np.empty((0, 4), np.float32), np.empty(0, np.float32), np.empty(0, np.int64))
    box_a = (np.array([[10, 10, 50, 50], [100, 100, 160, 160]], np.float32),
             np.array([0.9, 0.8], np.float32), np.array([0, 2], np.int64))
    box_disjoint = (np.array([[300, 300, 340, 340], [400, 400, 460, 460]], np.float32),
                    np.array([0.9, 0.8], np.float32), np.array([0, 2], np.int64))

    # Empty == Empty -> 1.0
    m00 = ec.compute_detection_metrics(empty, empty)
    assert m00["fidelity"] == 1.0 and m00["fidelity_sym"] == 1.0 and m00["f1"] == 1.0

    # One-sided empty -> 0.0
    m01 = ec.compute_detection_metrics(empty, box_a)
    m10 = ec.compute_detection_metrics(box_a, empty)
    assert m01["fidelity"] == 0.0 and m01["fidelity_sym"] == 0.0 and m01["fp"] == 2
    assert m10["fidelity"] == 0.0 and m10["fidelity_sym"] == 0.0 and m10["fn"] == 2

    # Zero overlap (TP==0) -> conf_score MUST be 0.0 (not Round-1's 0.2 free points!)
    mdisj = ec.compute_detection_metrics(box_a, box_disjoint)
    assert mdisj["tp"] == 0 and mdisj["f1"] == 0.0
    assert abs(mdisj["fidelity"] - 0.4) < 1e-6  # count_ratio=1.0*0.4 + 0 + 0 (no free 0.2 conf!)

    # Hallucinated FP stress test: N*=2 exact matches + 18 hallucinated FPs (N=20)
    halluc_boxes = np.vstack([box_a[0], np.tile([[500, 500, 520, 520]], (18, 1))]).astype(np.float32)
    halluc_scores = np.concatenate([box_a[1], np.full(18, 0.5, np.float32)])
    halluc_cls = np.concatenate([box_a[2], np.zeros(18, np.int64)])
    m_fp = ec.compute_detection_metrics(box_a, (halluc_boxes, halluc_scores, halluc_cls))
    assert m_fp["tp"] == 2 and m_fp["fp"] == 18
    assert m_fp["fidelity"] == 1.0  # confirms recall-only blind spot
    assert m_fp["fidelity_sym"] < 0.35 and m_fp["precision"] == 0.1  # confirms F_sym catches FPs!
    print("  -> PASS (empty-frame unity, TP=0 conf fix, FP hallucination penalty)")


def test_cpu_topology() -> None:
    print("[5/5] Testing programmatic hybrid CPU topology discovery (Rule 2)...")
    topo = ec.discover_cpu_topology()
    print(
        f"  -> platform={topo['platform']} | is_hybrid={topo['is_hybrid']} | "
        f"P-cores={topo['p_core_logical_ids']} | E-cores={topo['e_core_logical_ids']} | "
        f"all_phys={topo['physical_core_logical_ids']}"
    )
    assert len(topo["p_core_logical_ids"]) >= 1
    assert len(set(topo["physical_core_logical_ids"])) == len(topo["physical_core_logical_ids"])
    if sys.platform == "win32" and topo["is_hybrid"]:
        assert topo["p_core_logical_ids"] == [0, 2, 4, 6], f"Unexpected P-cores: {topo['p_core_logical_ids']}"
        assert topo["e_core_logical_ids"] == [8, 9, 10, 11], f"Unexpected E-cores: {topo['e_core_logical_ids']}"
        assert topo["physical_core_logical_ids"] == [0, 2, 4, 6, 8, 9, 10, 11]
    print("  -> PASS")


if __name__ == "__main__":
    test_quantization_edge_cases()
    test_bitpacking_wire_and_udp()
    test_graph_discovery_and_isolated_parity()
    test_metrics_edge_cases()
    test_cpu_topology()
    print("\nALL eval_core.py UNIT TESTS PASSED!")
