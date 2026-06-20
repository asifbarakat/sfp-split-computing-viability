#!/usr/bin/env python3
"""Split-feasibility audit: a spec-sheet-computable leaderboard of split-transmission payload
across detection backbones and named detectors, with zero training.

Payload rule (stated loudly): the split transmits the backbone feature levels a detection neck/head
consumes -- the levels at strides {8,16,32} (FPN inputs C3/C4/C5). P6/P7 are derived in the neck on
the cloud side and do NOT cross the split. Payload is the analytic raw INT8 volume

    payload = sum_l C_l * H_l * W_l   bytes   (1 byte/elem, INT8),   H_l = W_l = R / stride_l

an upper bound on transmitted volume under native-feature extraction -- NOT what a learned codec
could achieve. Computed at a common 640x640 (controlled comparison isolating channel width) and 512.

Sources: timm backbones (feature_info, authoritative); named detectors via hooked real tensors
(ultralytics Detect-input; torchvision backbone.body). Transformer detectors are handled separately
(boundary of applicability) -- they lack a clean fixed-tensor backbone->head split.

Usage:  python audit_split_feasibility.py            # validation set (~18)
        python audit_split_feasibility.py --full     # full leaderboard -> JSON + CSV
"""
from __future__ import annotations
import argparse, csv, json, time, warnings
from pathlib import Path
import numpy as np

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parent
BUDGETS = {"1MB_IoT": 1024 * 1024, "270KB_tight": 270 * 1024, "50KB_LoRa": 50 * 1024}
FPN_STRIDES = (8, 16, 32)


def payload_bytes(levels, res):
    tot = 0
    for stride, ch in levels:
        if stride in FPN_STRIDES:
            hw = res // stride
            tot += ch * hw * hw
    return tot


def verdicts(levels, res):
    p = payload_bytes(levels, res)
    return {b: bool(p <= lim) for b, lim in BUDGETS.items()}


def max_splittable_res(levels, budget, lo=160, hi=1280, step=32):
    best = 0
    for r in range(lo, hi + 1, step):
        if payload_bytes(levels, r) <= budget:
            best = r
    return best


def _row(model, source, kind, family, levels, params_m, gflops, native=None):
    fpn = [(s, c) for s, c in levels if s in FPN_STRIDES]
    return {
        "model": model, "source": source, "kind": kind, "family": family,
        "params_M": round(params_m, 2),
        "gflops_640": round(gflops, 1) if gflops else None,
        "n_levels_ge8": len(fpn),
        "strides": [s for s, _ in fpn],
        "stride8_ch": next((c for s, c in fpn if s == 8), None),
        "payload_kb_640": round(payload_bytes(levels, 640) / 1024, 1),
        "payload_kb_512": round(payload_bytes(levels, 512) / 1024, 1),
        "payload_kb_native": round(payload_bytes(levels, native) / 1024, 1) if native else None,
        "native_res": native,
        "verdict_640": verdicts(levels, 640),
        "max_res_1MB": max_splittable_res(levels, BUDGETS["1MB_IoT"]),
        "serialized": False,
    }


def _flops(model, res=640):
    try:
        import torch
        from thop import profile
        macs, _ = profile(model, inputs=(torch.randn(1, 3, res, res),), verbose=False)
        return macs * 2 / 1e9
    except Exception:
        return None


def timm_rows(names, want_flops=True):
    import timm
    rows = []
    for n in names:
        try:
            m = timm.create_model(n, features_only=True, pretrained=False).eval()
            levels = list(zip(m.feature_info.reduction(), m.feature_info.channels()))
            params = sum(p.numel() for p in m.parameters()) / 1e6
            fam = n.split("_")[0].rstrip("0123456789")
            rows.append(_row(n, "timm", "backbone", fam, levels, params,
                             _flops(m) if want_flops else None))
        except Exception as e:
            print(f"  [skip timm] {n}: {type(e).__name__} {str(e)[:50]}")
    return rows


def detector_rows():
    """Named detectors with REAL hooked feature shapes at 640 (ground truth for the leaderboard)."""
    import torch
    rows = []
    # ---- ultralytics: hook the BACKBONE SFP layers (the actual split point), not the Detect/neck
    #      input -- for YOLO11/26 the backbone Layer 4 (128 ch) differs from the neck P3 (64 ch).
    try:
        from ultralytics import YOLO
        uy = {"YOLOv5n": ("yolov5nu.pt", [4, 6, 9]), "YOLOv8n": ("yolov8n.pt", [4, 6, 9]),
              "YOLOv8s": ("yolov8s.pt", [4, 6, 9]), "YOLOv8m": ("yolov8m.pt", [4, 6, 9]),
              "YOLO11n": ("yolo11n.pt", [4, 6, 10]), "YOLO11s": ("yolo11s.pt", [4, 6, 10])}
        for name, (w, layers) in uy.items():
            try:
                net = YOLO(w).model.eval()
                cap = {}
                hs = [net.model[l].register_forward_hook(
                        (lambda L: (lambda mod, i, o: cap.__setitem__(L, o)))(l)) for l in layers]
                with torch.no_grad():
                    net(torch.zeros(1, 3, 640, 640))
                for h in hs:
                    h.remove()
                feats = [cap[l] for l in layers]
                levels = [(640 // f.shape[2], f.shape[1]) for f in feats]
                params = sum(p.numel() for p in net.parameters()) / 1e6
                rows.append(_row(name, "ultralytics", "detector", "YOLO", levels, params, None, native=640))
            except Exception as e:
                print(f"  [skip yolo] {name}: {type(e).__name__} {str(e)[:50]}")
    except Exception as e:
        print(f"  [skip ultralytics] {e}")
    # ---- torchvision: hook backbone.body (C2-C5 native channels) ----
    try:
        import torchvision.models.detection as det
        tv = {
            "FasterRCNN-R50-FPN": det.fasterrcnn_resnet50_fpn,
            "FasterRCNN-MobileNetV3": det.fasterrcnn_mobilenet_v3_large_fpn,
            "RetinaNet-R50-FPN": det.retinanet_resnet50_fpn,
            "FCOS-R50-FPN": det.fcos_resnet50_fpn,
        }
        for name, ctor in tv.items():
            try:
                model = ctor(weights=None, weights_backbone=None).eval()
                body = model.backbone.body
                cap = {}
                h = body.register_forward_hook(lambda mod, i, o: cap.__setitem__("o", o))
                with torch.no_grad():
                    body(torch.randn(1, 3, 640, 640))
                h.remove()
                o = cap["o"]
                levels = [(640 // t.shape[2], t.shape[1]) for t in o.values()]
                params = sum(p.numel() for p in model.parameters()) / 1e6
                rows.append(_row(name, "torchvision", "detector", name.split("-")[0],
                                 levels, params, None, native=800))
            except Exception as e:
                print(f"  [skip tv] {name}: {type(e).__name__} {str(e)[:50]}")
    except Exception as e:
        print(f"  [skip torchvision] {e}")
    return rows


def regress(rows, xkey, ykey="payload_kb_640"):
    xs = [r[xkey] for r in rows if r.get(xkey) and r.get(ykey)]
    ys = [r[ykey] for r in rows if r.get(xkey) and r.get(ykey)]
    if len(xs) < 3:
        return None, len(xs)
    lx, ly = np.log10(xs), np.log10(ys)
    yh = np.polyval(np.polyfit(lx, ly, 1), lx)
    r2 = 1 - ((ly - yh) ** 2).sum() / ((ly - ly.mean()) ** 2).sum()
    return round(float(r2), 3), len(xs)


def spearman(rows, xkey, ykey="payload_kb_640"):
    """Rank correlation (scale-free, tie-aware), robust to the log-log fit assumption."""
    from scipy.stats import spearmanr
    xs = [r[xkey] for r in rows if r.get(xkey) and r.get(ykey)]
    ys = [r[ykey] for r in rows if r.get(xkey) and r.get(ykey)]
    if len(xs) < 3:
        return None
    rho, _ = spearmanr(xs, ys)
    return round(float(rho), 3)


def _ols_resid(y, cols):
    A = np.column_stack([np.ones(len(y))] + cols)
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ beta


def partial_corr(rows, xkey, controls, ykey="payload_kb_640"):
    """Partial correlation of x and y (log space) controlling for `controls` (list of keys)."""
    sel = [r for r in rows if r.get(xkey) and r.get(ykey) and all(r.get(c) for c in controls)]
    if len(sel) < 5:
        return None
    y = np.log10([r[ykey] for r in sel])
    x = np.log10([r[xkey] for r in sel])
    cols = [np.log10([r[c] for r in sel]) for c in controls]
    rx, ry = _ols_resid(x, cols), _ols_resid(y, cols)
    return round(float(np.corrcoef(rx, ry)[0, 1]), 3)


def bootstrap_r2_ci(rows, xkey, ykey="payload_kb_640", n=2000, seed=42):
    """Percentile 95% CI on the log-log R^2 by resampling backbones with replacement."""
    sel = [(r[xkey], r[ykey]) for r in rows if r.get(xkey) and r.get(ykey)]
    if len(sel) < 5:
        return None
    rng = np.random.default_rng(seed)
    arr = np.array(sel, dtype=float)
    N, out = len(arr), []
    for _ in range(n):
        idx = rng.integers(0, N, N)
        lx, ly = np.log10(arr[idx, 0]), np.log10(arr[idx, 1])
        sstot = ((ly - ly.mean()) ** 2).sum()
        if sstot == 0:
            continue
        yh = np.polyval(np.polyfit(lx, ly, 1), lx)
        out.append(1 - ((ly - yh) ** 2).sum() / sstot)
    lo, hi = np.percentile(out, [2.5, 97.5])
    return [round(float(lo), 3), round(float(hi), 3)]


VALIDATION_SET = [
    "resnet18", "resnet50", "resnet101", "mobilenetv2_100", "mobilenetv3_large_100",
    "mobilenetv3_small_100", "efficientnet_b0", "efficientnet_b3", "tf_efficientnetv2_s",
    "regnety_016", "regnety_032", "regnety_080", "convnext_tiny", "convnext_small",
    "ghostnet_100", "fbnetv3_b", "repvgg_a2", "cspresnet50",
]

FULL_SET = sorted(set(VALIDATION_SET + [
    # resnet / resnext / wide
    "resnet26", "resnet34", "resnet152", "resnext50_32x4d", "resnext101_32x8d", "wide_resnet50_2",
    "res2net50_26w_4s", "resnest50d", "seresnet50", "ecaresnet50d",
    # mobile / efficient
    "mobilenetv2_050", "mobilenetv2_140", "efficientnet_b1", "efficientnet_b2", "efficientnet_b4",
    "efficientnet_b5", "efficientnet_lite0", "tf_efficientnetv2_b0", "tf_efficientnetv2_m",
    "mnasnet_100", "semnasnet_100", "spnasnet_100", "rexnet_100", "rexnet_150",
    "ghostnetv2_100", "fbnetv3_d", "fbnetv3_g", "tinynet_a", "tinynet_b", "lcnet_100", "lcnet_050",
    "mixnet_s", "mixnet_l", "hardcorenas_a", "hardcorenas_f",
    # regnet
    "regnetx_002", "regnetx_008", "regnetx_016", "regnetx_032", "regnetx_080",
    "regnety_002", "regnety_008", "regnety_160",
    # convnext / modern
    "convnext_atto", "convnext_femto", "convnext_pico", "convnext_nano", "convnext_base",
    "convnextv2_nano", "edgenext_small", "edgenext_x_small",
    # dense / dla / hrnet / nfnet
    "densenet121", "densenet169", "densenet201", "dla34", "dla60", "dla102",
    "hrnet_w18", "hrnet_w32", "eca_nfnet_l0",
    # repvgg / csp / darknet
    "repvgg_a0", "repvgg_a1", "repvgg_b0", "cspdarknet53", "cspresnext50", "darknet53",
    # mobile-vit / hybrid (some may lack features_only -> skip)
    "mobilevit_s", "mobilevit_xs", "mobileone_s0", "mobileone_s2", "mobileone_s4",
    "fastvit_t8", "fastvit_sa12", "repghostnet_100", "pvt_v2_b0",
]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--no-flops", action="store_true")
    args = ap.parse_args()
    names = FULL_SET if args.full else VALIDATION_SET

    t0 = time.time()
    rows = timm_rows(names, want_flops=not args.no_flops)
    if args.full:
        rows += detector_rows()
    rows.sort(key=lambda r: r["payload_kb_640"])

    bb = [r for r in rows if r["kind"] == "backbone"]
    print(f"\nbackbones={len(bb)}  detectors={len(rows)-len(bb)}  total={len(rows)}")
    r2p, n = regress(bb, "params_M"); r2f, _ = regress(bb, "gflops_640"); r2s, _ = regress(bb, "stride8_ch")
    print(f"=== payload@640 decoupling (timm backbones, N={n}, log-log R^2) ===")
    print(f"  vs params: {r2p}   vs GFLOPs: {r2f}   vs stride-8 ch: {r2s}")
    # robustness: Spearman rank corr, partial corr (width | params, FLOPs), bootstrap CI on R^2
    sp_p, sp_f, sp_s = spearman(bb, "params_M"), spearman(bb, "gflops_640"), spearman(bb, "stride8_ch")
    pc_s = partial_corr(bb, "stride8_ch", ["params_M", "gflops_640"])
    ci_p, ci_f, ci_s = (bootstrap_r2_ci(bb, "params_M"), bootstrap_r2_ci(bb, "gflops_640"),
                        bootstrap_r2_ci(bb, "stride8_ch"))
    print(f"  Spearman rho -> params: {sp_p}  GFLOPs: {sp_f}  stride-8 ch: {sp_s}")
    print(f"  partial corr (stride-8 width | params, FLOPs): {pc_s}")
    print(f"  bootstrap 95% CI on R^2 -> params {ci_p}  GFLOPs {ci_f}  stride-8 {ci_s}")
    # counterexamples: same param-class, opposite 1MB verdict
    fits = [r for r in bb if r["verdict_640"]["1MB_IoT"]]
    fails = [r for r in bb if not r["verdict_640"]["1MB_IoT"]]
    print(f"  fit 1MB: {len(fits)}/{len(bb)}   | lightest that FAILS: "
          f"{min(fails, key=lambda r: r['params_M'])['model'] if fails else '-'} "
          f"| heaviest that FITS: {max(fits, key=lambda r: r['params_M'])['model'] if fits else '-'}")

    out = REPO / "pi5_results"; out.mkdir(exist_ok=True)
    tag = "full" if args.full else "validation"
    (out / f"audit_{tag}.json").write_text(json.dumps(
        {"n": len(rows), "n_backbones": len(bb), "r2_params": r2p, "r2_flops": r2f,
         "r2_stride8": r2s, "spearman_params": sp_p, "spearman_flops": sp_f, "spearman_stride8": sp_s,
         "partial_stride8_given_params_flops": pc_s,
         "r2_ci_params": ci_p, "r2_ci_flops": ci_f, "r2_ci_stride8": ci_s,
         "budgets": BUDGETS, "rows": rows}, indent=2))
    if args.full:
        cols = ["model", "source", "kind", "family", "params_M", "gflops_640", "n_levels_ge8",
                "stride8_ch", "payload_kb_640", "payload_kb_512", "max_res_1MB", "serialized"]
        csv_path = REPO / "paper" / "tables" / "leaderboard.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader(); w.writerows(rows)
        print(f"[saved] {csv_path}")
    print(f"[saved] pi5_results/audit_{tag}.json  [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
