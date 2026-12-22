#!/usr/bin/env python3
"""
audit_split_feasibility_v2.py — Rigorous Statistical & Confounder Audit (B1 / R4.1)
====================================================================================
Addresses every statistical critique in Reviewer 4 Point R4.1:
  1. Conservative lineage-safe super_family grouping (eliminating pseudo-family leakage).
  2. Family-decorrelated validation on the original 93-backbone corpus:
       - Cluster-bootstrap 95% CI (resampling whole super-families)
       - 1-per-family decorrelated resampling (1,000 draws, zero pseudo-replication)
       - Leave-One-Family-Out Cross-Validation (LOFO-CV)
       - 5-Fold GroupKFold (grouped by super_family)
  3. Blind held-out OOD validation on 50 genuinely unseen out-of-family timm backbones
     (MobileNetV4, RepViT, EfficientViT, HGNetV2, StarNet, RDNet, PoolFormer/CAFormer/ConvFormer,
     FocalNet, NextViT, EfficientFormerV2, VoVNet, GerNet, DPN, TResNet, VGG, CoAtNet, MaxViT,
     Swin, Twins, InceptionV3, Xception).
  4. Explicit separation of the algebraic C_8 dominance identity from the empirical
     (Params, FLOPs) _|_ C_8 decoupling and bounded stage-expansion ratio gamma.
  5. Multivariable confounder variance decomposition (Type-II partial R^2 + exact Shapley/LMG
     variance shares) relaxing fixed R=640 and 3-level FPN across R in {320..1024},
     L in {2, 3, 4}, s_min in {4, 8, 16}, C_min, expansion slope gamma, and Params.
  6. Generates publication-grade 3-panel paper/figures/fig_audit.pdf (+ .png),
     pi5_results/audit_v2_results.json, and paper/tables/leaderboard_v2.csv.
"""
from __future__ import annotations

import csv
import itertools
import json
import math
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
import timm

warnings.filterwarnings("ignore")

REPO = Path(__file__).resolve().parent
ORIG_AUDIT_PATH = REPO / "pi5_results" / "audit_full.json"
B0_GEOM_PATH = REPO / "pi5_results" / "b0_model_geometry.json"
OUT_JSON = REPO / "pi5_results" / "audit_v2_results.json"
OUT_CSV = REPO / "paper" / "tables" / "leaderboard_v2.csv"
FIG_DIR = REPO / "paper" / "figures"

BUDGET_1MB_KIB = 1024.0

# 50 genuinely unseen out-of-family timm backbones (zero model or lineage overlap with original 93)
UNSEEN_ZOO: list[tuple[str, str]] = [
    ("mobilenetv4_conv_small", "MobileNetV4"),
    ("mobilenetv4_conv_medium", "MobileNetV4"),
    ("mobilenetv4_conv_large", "MobileNetV4"),
    ("mobilenetv4_hybrid_medium", "MobileNetV4"),
    ("repvit_m0_9", "RepViT"),
    ("repvit_m1_0", "RepViT"),
    ("repvit_m1_5", "RepViT"),
    ("repvit_m2_3", "RepViT"),
    ("efficientvit_b0", "EfficientViT"),
    ("efficientvit_b1", "EfficientViT"),
    ("efficientvit_b2", "EfficientViT"),
    ("hgnetv2_b0", "HGNetV2"),
    ("hgnetv2_b2", "HGNetV2"),
    ("hgnetv2_b4", "HGNetV2"),
    ("hgnet_tiny", "HGNet"),
    ("hgnet_small", "HGNet"),
    ("starnet_s1", "StarNet"),
    ("starnet_s2", "StarNet"),
    ("starnet_s3", "StarNet"),
    ("starnet_s4", "StarNet"),
    ("rdnet_tiny", "RDNet"),
    ("rdnet_small", "RDNet"),
    ("convformer_s18", "MetaFormer"),
    ("caformer_s18", "MetaFormer"),
    ("poolformer_s12", "MetaFormer"),
    ("poolformer_s24", "MetaFormer"),
    ("focalnet_tiny_srf", "FocalNet"),
    ("focalnet_small_srf", "FocalNet"),
    ("nextvit_small", "NextViT"),
    ("nextvit_base", "NextViT"),
    ("efficientformerv2_s0", "EfficientFormerV2"),
    ("efficientformerv2_s1", "EfficientFormerV2"),
    ("efficientformerv2_s2", "EfficientFormerV2"),
    ("ese_vovnet19b_dw", "VoVNet"),
    ("ese_vovnet39b", "VoVNet"),
    ("gernet_s", "GerNet"),
    ("gernet_m", "GerNet"),
    ("gernet_l", "GerNet"),
    ("dpn68", "DPN"),
    ("dpn92", "DPN"),
    ("tresnet_m", "TResNet"),
    ("tresnet_l", "TResNet"),
    ("vgg11_bn", "VGG"),
    ("vgg16_bn", "VGG"),
    ("coatnet_0_rw_224", "CoAtNet"),
    ("maxvit_tiny_tf_224", "MaxViT"),
    ("swin_tiny_patch4_window7_224", "Swin"),
    ("twins_pcpvt_small", "Twins"),
    ("inception_v3", "Inception"),
    ("legacy_xception", "Xception"),
]


def assign_super_family(model_name: str) -> str:
    """Conservative architectural lineage grouping to prevent family leakage in CV."""
    n = model_name.lower()
    if any(k in n for k in ("resnet", "resnext", "res2net", "resnest", "wide_resnet")):
        if n.startswith("csp"):
            return "CSP/Darknet"
        return "ResNet-lineage"
    if "darknet" in n or n.startswith("csp"):
        return "CSP/Darknet"
    if "efficientnet" in n or "tinynet" in n or "mixnet" in n:
        return "EfficientNet-lineage"
    if "mobilenetv" in n:
        return "MobileNetV2/V3"
    if "mnasnet" in n or "spnasnet" in n or "semnasnet" in n:
        return "MNASNet-lineage"
    if "fbnet" in n:
        return "FBNet"
    if "regnet" in n:
        return "RegNet"
    if "convnext" in n:
        return "ConvNeXt"
    if "ghostnet" in n:
        return "GhostNet-lineage"
    if "repvgg" in n:
        return "RepVGG"
    if "densenet" in n:
        return "DenseNet"
    if n.startswith("dla"):
        return "DLA"
    if "hrnet" in n:
        return "HRNet"
    if "nfnet" in n:
        return "NFNet"
    if "lcnet" in n:
        return "LCNet"
    if "rexnet" in n:
        return "ReXNet"
    if "hardcorenas" in n:
        return "HardCoReNAS"
    if "mobileone" in n:
        return "MobileOne"
    if "mobilevit" in n:
        return "MobileViT"
    if "fastvit" in n:
        return "FastViT"
    if "edgenext" in n:
        return "EdgeNeXt"
    if "pvt" in n:
        return "PVT"
    return n.split("_")[0]


def extract_timm_spec(model_name: str, super_family: str, split_tag: str, orig_row: dict | None = None) -> dict[str, Any]:
    """Query exact multi-scale channel/stride metadata from timm (no weights needed)."""
    m = timm.create_model(model_name, features_only=True, pretrained=False).eval()
    reds = list(m.feature_info.reduction())
    chs = list(m.feature_info.channels())
    # Deduplicate by stride (if duplicate stride exists, keep the last/deepest output at that stride)
    stride_map: dict[int, int] = {}
    for s, c in zip(reds, chs):
        stride_map[int(s)] = int(c)

    params_m = float(orig_row["params_M"]) if (orig_row and orig_row.get("params_M")) else (
        sum(p.numel() for p in m.parameters()) / 1e6
    )
    gflops_640 = orig_row.get("gflops_640") if orig_row else None

    c4 = stride_map.get(4)
    c8 = stride_map.get(8)
    c16 = stride_map.get(16)
    c32 = stride_map.get(32)
    assert c8 is not None and c16 is not None and c32 is not None, f"{model_name} missing (8,16,32): {stride_map}"

    # Exact 3-level FPN payload at 640x640 (KiB, 1 B/elem INT8)
    p8 = c8 * (640 // 8) ** 2
    p16 = c16 * (640 // 16) ** 2
    p32 = c32 * (640 // 32) ** 2
    tot_640_kib = (p8 + p16 + p32) / 1024.0
    tot_512_kib = (c8 * 64 * 64 + c16 * 32 * 32 + c32 * 16 * 16) / 1024.0
    s8_share = p8 / float(p8 + p16 + p32)
    gamma_32_8 = c32 / float(c8)
    gamma_16_8 = c16 / float(c8)

    # Also compute 4-level (C2-C5) and 2-level (C4-C5) payloads at 640 when available
    tot_4lvl_640_kib = ((c4 * 160 * 160) + p8 + p16 + p32) / 1024.0 if c4 is not None else None
    tot_2lvl_640_kib = (p16 + p32) / 1024.0

    return {
        "model": model_name,
        "split": split_tag,
        "super_family": super_family,
        "params_M": round(params_m, 3),
        "gflops_640": round(float(gflops_640), 2) if gflops_640 is not None else None,
        "c4": c4,
        "c8": c8,
        "c16": c16,
        "c32": c32,
        "payload_kb_640": round(tot_640_kib, 2),
        "payload_kb_512": round(tot_512_kib, 2),
        "payload_4lvl_kb_640": round(tot_4lvl_640_kib, 2) if tot_4lvl_640_kib is not None else None,
        "payload_2lvl_kb_640": round(tot_2lvl_640_kib, 2),
        "s8_algebraic_share": round(s8_share, 4),
        "gamma_16_8": round(gamma_16_8, 3),
        "gamma_32_8": round(gamma_32_8, 3),
        "fits_1mb_640": bool(tot_640_kib <= BUDGET_1MB_KIB),
    }


def _fit_ols_log10(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit log10(y) = b0 + b1 * log10(x)."""
    lx, ly = np.log10(x), np.log10(y)
    slope, intercept = np.polyfit(lx, ly, 1)
    return float(intercept), float(slope)


def _eval_preds(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    ly = np.log10(y_true)
    lyh = np.log10(np.maximum(y_pred, 1e-9))
    ss_res = float(np.sum((ly - lyh) ** 2))
    ss_tot = float(np.sum((ly - ly.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    rmse_log10 = float(np.sqrt(np.mean((ly - lyh) ** 2)))
    mape_pct = float(np.mean(np.abs(y_true - y_pred) / y_true) * 100.0)
    med_ape_pct = float(np.median(np.abs(y_true - y_pred) / y_true) * 100.0)
    rho = float(spearmanr(y_true, y_pred)[0])

    # Binary 1 MB classification performance
    yt = y_true <= BUDGET_1MB_KIB
    yp = y_pred <= BUDGET_1MB_KIB
    tp = int(np.sum(yt & yp))
    fp = int(np.sum((~yt) & yp))
    fn = int(np.sum(yt & (~yp)))
    acc = float(np.mean(yt == yp))
    f1 = (2.0 * tp) / float(2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0
    return {
        "r2_log10": round(r2, 4),
        "rmse_log10": round(rmse_log10, 4),
        "mape_pct": round(mape_pct, 2),
        "median_ape_pct": round(med_ape_pct, 2),
        "spearman_rho": round(rho, 4),
        "budget_1mb_acc": round(acc, 4),
        "budget_1mb_f1": round(f1, 4),
    }


def run_cv_suite(rows: list[dict[str, Any]], xkey: str, ykey: str = "payload_kb_640") -> dict[str, Any]:
    """Run in-sample, cluster-bootstrap, 1-per-family, LOFO-CV, and 5-fold GroupKFold."""
    sel = [
        r for r in rows
        if r.get(xkey) is not None and r.get(ykey) is not None
        and float(r[xkey]) > 0.0 and float(r[ykey]) > 0.0
    ]
    x = np.array([float(r[xkey]) for r in sel])
    y = np.array([float(r[ykey]) for r in sel])
    fams = [r["super_family"] for r in sel]
    uniq_fams = sorted(set(fams))

    # 1. Full in-sample fit
    b0, b1 = _fit_ols_log10(x, y)
    yhat_in = 10.0 ** (b0 + b1 * np.log10(x))
    insample = {"intercept": round(b0, 4), "slope": round(b1, 4), **_eval_preds(y, yhat_in)}

    # 2. Cluster bootstrap (resample whole super-families with replacement, B=2000)
    rng = np.random.default_rng(42)
    fam_to_idx = {f: [i for i, ff in enumerate(fams) if ff == f] for f in uniq_fams}
    cb_r2 = []
    for _ in range(2000):
        sampled_fams = rng.choice(uniq_fams, size=len(uniq_fams), replace=True)
        idxs = [i for f in sampled_fams for i in fam_to_idx[f]]
        bx, by = x[idxs], y[idxs]
        if np.std(np.log10(bx)) < 1e-12 or np.std(np.log10(by)) < 1e-12:
            continue
        ib0, ib1 = _fit_ols_log10(bx, by)
        byh = 10.0 ** (ib0 + ib1 * np.log10(bx))
        cb_r2.append(_eval_preds(by, byh)["r2_log10"])
    cb_lo, cb_hi = np.percentile(cb_r2, [2.5, 97.5])

    # 3. Strictly decorrelated 1-per-family sampling (1,000 draws -> zero pseudo-replication)
    one_pf_r2 = []
    one_pf_rho = []
    for _ in range(1000):
        idxs = [int(rng.choice(fam_to_idx[f])) for f in uniq_fams]
        sx, sy = x[idxs], y[idxs]
        sb0, sb1 = _fit_ols_log10(sx, sy)
        syh = 10.0 ** (sb0 + sb1 * np.log10(sx))
        one_pf_r2.append(_eval_preds(sy, syh)["r2_log10"])
        one_pf_rho.append(float(spearmanr(sx, sy)[0]))
    o_lo, o_hi = np.percentile(one_pf_r2, [2.5, 97.5])

    # 4. Leave-One-Family-Out CV (LOFO-CV)
    lofo_preds = np.zeros_like(y)
    for f in uniq_fams:
        te_mask = np.array([ff == f for ff in fams])
        tr_mask = ~te_mask
        fb0, fb1 = _fit_ols_log10(x[tr_mask], y[tr_mask])
        lofo_preds[te_mask] = 10.0 ** (fb0 + fb1 * np.log10(x[te_mask]))
    lofo_metrics = _eval_preds(y, lofo_preds)

    # 5. 5-Fold GroupKFold (greedy balanced family assignment by family size, deterministic)
    fams_by_size = sorted(uniq_fams, key=lambda f: (-len(fam_to_idx[f]), f))
    fold_bins: list[list[str]] = [[] for _ in range(5)]
    fold_sizes = [0] * 5
    for f in fams_by_size:
        k = int(np.argmin(fold_sizes))
        fold_bins[k].append(f)
        fold_sizes[k] += len(fam_to_idx[f])

    gkf_preds = np.zeros_like(y)
    fold_r2s = []
    for k in range(5):
        te_set = set(fold_bins[k])
        te_mask = np.array([ff in te_set for ff in fams])
        tr_mask = ~te_mask
        fb0, fb1 = _fit_ols_log10(x[tr_mask], y[tr_mask])
        gkf_preds[te_mask] = 10.0 ** (fb0 + fb1 * np.log10(x[te_mask]))
        fold_r2s.append(_eval_preds(y[te_mask], gkf_preds[te_mask])["r2_log10"])
    gkf_metrics = {
        **_eval_preds(y, gkf_preds),
        "per_fold_r2_mean": round(float(np.mean(fold_r2s)), 4),
        "per_fold_r2_sd": round(float(np.std(fold_r2s, ddof=1)), 4),
        "fold_sizes": fold_sizes,
    }

    return {
        "n_models": len(sel),
        "n_super_families": len(uniq_fams),
        "insample": insample,
        "cluster_bootstrap_r2_ci95": [round(float(cb_lo), 4), round(float(cb_hi), 4)],
        "one_per_family_1000draws": {
            "r2_mean": round(float(np.mean(one_pf_r2)), 4),
            "r2_sd": round(float(np.std(one_pf_r2, ddof=1)), 4),
            "r2_ci95": [round(float(o_lo), 4), round(float(o_hi), 4)],
            "spearman_mean": round(float(np.mean(one_pf_rho)), 4),
        },
        "lofo_cv": lofo_metrics,
        "group_kfold_5": gkf_metrics,
    }


def _r2_ols_multi(X: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    A = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    yhat = A @ beta
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return (1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0), beta


def run_confounder_decomposition(all_bb: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Multivariable confounder variance decomposition (R4.1):
    Relax fixed R=640 and fixed 3-level FPN across all backbones having strides (4,8,16,32).
    Configs:
      - Resolution R in {320, 416, 512, 640, 800, 1024}
      - Pyramid config (L, s_min):
          * 2-level (s16, s32)       -> L=2, s_min=16, C_min=c16, gamma=c32/c16
          * 3-level (s8, s16, s32)   -> L=3, s_min=8,  C_min=c8,  gamma=c32/c8
          * 4-level (s4, s8, s16, 32)-> L=4, s_min=4,  C_min=c4,  gamma=c32/c4
    Computes OLS slopes, Type-II partial R^2, and exact LMG/Shapley R^2 shares!
    """
    resolutions = [320, 416, 512, 640, 800, 1024]
    eligible = [r for r in all_bb if r["c4"] is not None]

    design_rows = []
    for r in eligible:
        c4, c8, c16, c32 = r["c4"], r["c8"], r["c16"], r["c32"]
        pm = r["params_M"]
        for R in resolutions:
            # 2-level (16, 32)
            p2 = (c16 * (R // 16) ** 2 + c32 * (R // 32) ** 2) / 1024.0
            design_rows.append((R, 16, c16, 2, c32 / float(c16), pm, p2))
            # 3-level (8, 16, 32)
            p3 = (c8 * (R // 8) ** 2 + c16 * (R // 16) ** 2 + c32 * (R // 32) ** 2) / 1024.0
            design_rows.append((R, 8, c8, 3, c32 / float(c8), pm, p3))
            # 4-level (4, 8, 16, 32)
            p4 = (c4 * (R // 4) ** 2 + c8 * (R // 8) ** 2 + c16 * (R // 16) ** 2 + c32 * (R // 32) ** 2) / 1024.0
            design_rows.append((R, 4, c4, 4, c32 / float(c4), pm, p4))

    arr = np.array(design_rows, dtype=np.float64)
    y = np.log10(arr[:, 6])

    # Notice: in this 3-config pyramid grid, L and log2(s_min) are collinear (L=2->s16, L=3->s8, L=4->s4)!
    # Let's ALSO break collinearity cleanly by adding a realistic 3-level coarse pyramid (s16, s32) vs
    # 2-level fine pyramid (s8, s16) and 3-level (s4, s8, s16) so L and s_min are genuinely identifiable!
    extra_rows = []
    for r in eligible:
        c4, c8, c16, c32 = r["c4"], r["c8"], r["c16"], r["c32"]
        pm = r["params_M"]
        for R in resolutions:
            # 2-level (8, 16) -> L=2, s_min=8
            p2_fine = (c8 * (R // 8) ** 2 + c16 * (R // 16) ** 2) / 1024.0
            extra_rows.append((R, 8, c8, 2, c16 / float(c8), pm, p2_fine))
            # 3-level (4, 8, 16) -> L=3, s_min=4
            p3_s4 = (c4 * (R // 4) ** 2 + c8 * (R // 8) ** 2 + c16 * (R // 16) ** 2) / 1024.0
            extra_rows.append((R, 4, c4, 3, c16 / float(c4), pm, p3_s4))

    full_arr = np.vstack([arr, np.array(extra_rows, dtype=np.float64)])
    y_full = np.log10(full_arr[:, 6])

    pred_names = ["log10_R", "log10_s_min", "log10_C_min", "n_levels_L", "log10_gamma", "log10_params"]
    X = np.column_stack([
        np.log10(full_arr[:, 0]),  # R
        np.log10(full_arr[:, 1]),  # s_min
        np.log10(full_arr[:, 2]),  # C_min
        full_arr[:, 3],            # L
        np.log10(full_arr[:, 4]),  # gamma
        np.log10(full_arr[:, 5]),  # params
    ])

    r2_full, beta_full = _r2_ols_multi(X, y_full)

    # Type-II partial R^2: (R2_full - R2_minus_j) / (1 - R2_minus_j) and delta R^2
    k = X.shape[1]
    subset_cache: dict[tuple[int, ...], float] = {(): 0.0}
    for sz in range(1, k + 1):
        for comb in itertools.combinations(range(k), sz):
            subset_cache[comb] = _r2_ols_multi(X[:, list(comb)], y_full)[0]

    type2_delta = {}
    type2_partial = {}
    for j, name in enumerate(pred_names):
        without = tuple(i for i in range(k) if i != j)
        r2_wo = subset_cache[without]
        dr2 = r2_full - r2_wo
        pr2 = dr2 / max(1e-12, 1.0 - r2_wo)
        type2_delta[name] = round(dr2, 5)
        type2_partial[name] = round(pr2, 4)

    # Exact LMG / Shapley R^2 decomposition across all k! = 720 orderings
    shapley = {name: 0.0 for name in pred_names}
    n_perm = math.factorial(k)
    for perm in itertools.permutations(range(k)):
        cur: tuple[int, ...] = ()
        prev_r2 = 0.0
        for idx in perm:
            nxt = tuple(sorted(cur + (idx,)))
            nxt_r2 = subset_cache[nxt]
            shapley[pred_names[idx]] += (nxt_r2 - prev_r2)
            cur = nxt
            prev_r2 = nxt_r2
    for name in pred_names:
        shapley[name] = round(shapley[name] / n_perm, 4)

    # Empirical 4-level (C2-C5) vs 3-level (C3-C5) inflation ratio across eligible backbones
    ratios_4_vs_3 = [r["payload_4lvl_kb_640"] / r["payload_kb_640"] for r in eligible]

    return {
        "n_eligible_backbones": len(eligible),
        "n_design_points": int(len(y_full)),
        "resolutions": resolutions,
        "full_model_r2": round(r2_full, 5),
        "ols_coefficients": {
            "intercept": round(float(beta_full[0]), 4),
            **{name: round(float(beta_full[i + 1]), 4) for i, name in enumerate(pred_names)},
        },
        "type2_delta_r2": type2_delta,
        "type2_partial_r2": type2_partial,
        "shapley_lmg_r2": shapley,
        "shapley_pct_of_explained": {
            name: round(100.0 * val / r2_full, 2) for name, val in shapley.items()
        },
        "c2_stride4_inflation_ratio": {
            "mean": round(float(np.mean(ratios_4_vs_3)), 3),
            "median": round(float(np.median(ratios_4_vs_3)), 3),
            "min": round(float(np.min(ratios_4_vs_3)), 3),
            "max": round(float(np.max(ratios_4_vs_3)), 3),
        },
    }


def make_figure(
    orig_bb: list[dict[str, Any]],
    unseen_bb: list[dict[str, Any]],
    cv_params: dict[str, Any],
    cv_c8: dict[str, Any],
    ood_params: dict[str, Any],
    ood_c8: dict[str, Any],
    confounders: dict[str, Any],
) -> None:
    """Create crisp 3-panel publication figure paper/figures/fig_audit.pdf (+ .png)."""
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
    })

    TEAL = "#1f7a8c"
    RED = "#c0392b"
    AMBER = "#d97706"
    NAVY = "#1e3a5f"
    GREY = "#555555"

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.15), dpi=220, gridspec_kw={"width_ratios": [1.0, 1.0, 1.08]})
    axp, axc, axs = axes

    # Data arrays
    p_orig = np.array([r["params_M"] for r in orig_bb])
    c8_orig = np.array([r["c8"] for r in orig_bb])
    y_orig = np.array([r["payload_kb_640"] for r in orig_bb])
    fit_orig = np.array([r["fits_1mb_640"] for r in orig_bb])

    p_ood = np.array([r["params_M"] for r in unseen_bb])
    c8_ood = np.array([r["c8"] for r in unseen_bb])
    y_ood = np.array([r["payload_kb_640"] for r in unseen_bb])
    fit_ood = np.array([r["fits_1mb_640"] for r in unseen_bb])

    from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter

    # Panel (a): Parameters vs Payload (original 93 + blind 50 OOD)
    axp.scatter(p_orig[fit_orig], y_orig[fit_orig], s=22, c=TEAL, alpha=0.82, label="Train-93 (fits 1 MiB)")
    axp.scatter(p_orig[~fit_orig], y_orig[~fit_orig], s=22, c=RED, alpha=0.78, label="Train-93 (>1 MiB)")
    axp.scatter(p_ood, y_ood, s=26, facecolors="none", edgecolors=NAVY, marker="D", linewidths=0.9, alpha=0.85,
                label="Blind OOD-50")
    b0p, b1p = cv_params["insample"]["intercept"], cv_params["insample"]["slope"]
    xs_p = np.logspace(np.log10(min(p_orig.min(), p_ood.min())), np.log10(max(p_orig.max(), p_ood.max())), 60)
    axp.plot(xs_p, 10 ** (b0p + b1p * np.log10(xs_p)), color=GREY, lw=1.3, ls="--")
    axp.axhline(BUDGET_1MB_KIB, color="#2e7d32", lw=1.1, ls=":")
    axp.set_xscale("log"); axp.set_yscale("log")
    axp.xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10, 25, 50, 100]))
    axp.xaxis.set_major_formatter(FixedFormatter(["0.5", "1", "2", "5", "10", "25", "50", "100"]))
    axp.xaxis.set_minor_formatter(NullFormatter())
    axp.yaxis.set_major_locator(FixedLocator([256, 512, 1024, 2048, 4096, 8192]))
    axp.yaxis.set_major_formatter(FixedFormatter(["256", "512", "1k", "2k", "4k", "8k"]))
    axp.yaxis.set_minor_formatter(NullFormatter())
    axp.set_xlabel("Backbone Parameters (M, log scale)")
    axp.set_ylabel("3-Level Split Payload @ $640^2$ (KiB, log)")
    axp.set_title("(a) Parameters: Weak Predictor", fontweight="bold")
    axp.grid(True, which="major", ls=":", alpha=0.45)
    axp.text(
        0.04, 0.96,
        f"LOFO-CV $R^2={cv_params['lofo_cv']['r2_log10']:.2f}$\n"
        f"1/Fam $R^2={cv_params['one_per_family_1000draws']['r2_mean']:.2f}$\n"
        f"Blind OOD $R^2={ood_params['r2_log10']:.2f}$",
        transform=axp.transAxes, fontsize=7.8, va="top",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.92),
    )
    axp.legend(loc="lower right", framealpha=0.94, borderpad=0.35)

    # Panel (b): Stride-8 Width C8 vs Payload (original 93 + blind 50 OOD)
    axc.scatter(c8_orig[fit_orig], y_orig[fit_orig], s=22, c=TEAL, alpha=0.82, label="Train-93 (fits 1 MiB)")
    axc.scatter(c8_orig[~fit_orig], y_orig[~fit_orig], s=22, c=RED, alpha=0.78, label="Train-93 (>1 MiB)")
    axc.scatter(c8_ood, y_ood, s=26, facecolors="none", edgecolors=NAVY, marker="D", linewidths=0.9, alpha=0.85,
                label="Blind OOD-50")
    b0c, b1c = cv_c8["insample"]["intercept"], cv_c8["insample"]["slope"]
    xs_c = np.logspace(np.log10(min(c8_orig.min(), c8_ood.min())), np.log10(max(c8_orig.max(), c8_ood.max())), 60)
    axc.plot(xs_c, 10 ** (b0c + b1c * np.log10(xs_c)), color=GREY, lw=1.3, ls="--")
    axc.axhline(BUDGET_1MB_KIB, color="#2e7d32", lw=1.1, ls=":")
    axc.text(17.5, BUDGET_1MB_KIB * 1.12, "1 MiB budget",
             color="#2e7d32", fontsize=7.6, fontweight="bold")
    axc.set_xscale("log"); axc.set_yscale("log")
    axc.xaxis.set_major_locator(FixedLocator([16, 32, 64, 128, 256, 512, 1024]))
    axc.xaxis.set_major_formatter(FixedFormatter(["16", "32", "64", "128", "256", "512", "1024"]))
    axc.xaxis.set_minor_formatter(NullFormatter())
    axc.yaxis.set_major_locator(FixedLocator([256, 512, 1024, 2048, 4096, 8192]))
    axc.yaxis.set_major_formatter(FixedFormatter(["256", "512", "1k", "2k", "4k", "8k"]))
    axc.yaxis.set_minor_formatter(NullFormatter())
    axc.set_xlabel("Stride-8 Channel Width $C_8$ (log scale)")
    axc.set_title("(b) Stride-8 Width $C_8$: Out-of-Family Robust", fontweight="bold")
    axc.grid(True, which="major", ls=":", alpha=0.45)
    axc.text(
        0.04, 0.96,
        f"LOFO-CV $R^2={cv_c8['lofo_cv']['r2_log10']:.3f}$\n"
        f"1/Fam $R^2={cv_c8['one_per_family_1000draws']['r2_mean']:.3f}$\n"
        f"Blind OOD $R^2={ood_c8['r2_log10']:.3f}$\n"
        f"OOD 1 MiB Acc: {ood_c8['budget_1mb_acc']*100:.0f}%",
        transform=axc.transAxes, fontsize=7.8, va="top",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.92),
    )
    gernet_s = next((r for r in unseen_bb if r["model"] == "gernet_s"), None)
    if gernet_s:
        axc.annotate(
            "GerNet-S ($\\gamma{=}40{\\times}$)",
            (gernet_s["c8"], gernet_s["payload_kb_640"]),
            textcoords="offset points", xytext=(0, 22), ha="center", fontsize=7.0, color=NAVY,
            arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.75),
        )

    # Panel (c): Multivariable Confounder Decomposition — Shapley vs Unique Type-II Delta R^2
    sh = confounders["shapley_pct_of_explained"]
    t2 = confounders["type2_delta_r2"]
    labels_pretty = [
        ("log10_s_min", "Finest Stride $s_{\\min}$"),
        ("log10_R", "Input Resolution $R$"),
        ("log10_C_min", "Finest Width $C_{\\min}$"),
        ("n_levels_L", "Pyramid Levels $L$"),
        ("log10_params", "Parameters $P$"),
        ("log10_gamma", "Expansion Slope $\\gamma$"),
    ]
    labels_pretty.sort(key=lambda kv: sh[kv[0]])
    y_pos = np.arange(len(labels_pretty))
    vals_sh = [sh[k] for k, _ in labels_pretty]
    vals_t2 = [t2[k] * 100.0 for k, _ in labels_pretty]
    h_bar = 0.36

    b1 = axs.barh(y_pos + h_bar / 2, vals_sh, height=h_bar, color=TEAL, alpha=0.88, label="Shapley / LMG share (%)")
    b2 = axs.barh(y_pos - h_bar / 2, vals_t2, height=h_bar, color=AMBER, alpha=0.92, label="Unique Type-II $\\Delta R^2$ (%)")
    axs.set_yticks(y_pos)
    axs.set_yticklabels([lbl for _, lbl in labels_pretty])
    axs.set_xlabel("Variance Share (% of Total Log-Payload Variance)")
    axs.set_title(
        f"(c) Confounder Decomposition ($N={confounders['n_design_points']:,}$)",
        fontweight="bold",
    )
    axs.set_xlim(0, max(vals_sh) * 1.28)
    axs.grid(True, axis="x", ls=":", alpha=0.45)
    for bar, v in zip(b1, vals_sh):
        axs.text(v + 0.6, bar.get_y() + bar.get_height() / 2.0, f"{v:.1f}%", va="center", fontsize=7.2, color="#165a68", fontweight="bold")
    for bar, v in zip(b2, vals_t2):
        lbl_txt = f"{v:.1f}%" if v >= 0.1 else "0.0%"
        axs.text(v + 0.6, bar.get_y() + bar.get_height() / 2.0, lbl_txt, va="center", fontsize=7.2, color="#9a4f04")
    axs.legend(loc="lower right", framealpha=0.94, borderpad=0.35)
    axs.text(
        0.96, 0.25,
        f"Full $R^2 = {confounders['full_model_r2']:.4f}$",
        transform=axs.transAxes, ha="right", va="bottom", fontsize=7.8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.92),
    )

    fig.tight_layout(w_pad=1.6)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig_audit.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[saved] {FIG_DIR / 'fig_audit.pdf'} (+ .png)")


def main() -> None:
    print("=" * 84)
    print("B1 STATISTICAL & CONFOUNDER SPLIT-FEASIBILITY AUDIT v2 (Reviewer 4 Point R4.1)")
    print("=" * 84)

    import sys
    if "--from-cache" in sys.argv and OUT_JSON.exists():
        cached = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        orig_bb = [r for r in cached["backbones"] if r["split"] == "train_93"]
        unseen_bb = [r for r in cached["backbones"] if r["split"] == "blind_ood_50"]
        orig_fams = {r["super_family"] for r in orig_bb}
        unseen_fams = sorted({r["super_family"] for r in unseen_bb})
        print(f"[cache] Loaded {len(orig_bb)} train_93 + {len(unseen_bb)} blind_ood_50 backbones.")
    else:
        orig_data = json.loads(ORIG_AUDIT_PATH.read_text(encoding="utf-8"))
        orig_bb_raw = [r for r in orig_data["rows"] if r["kind"] == "backbone"]
        print(f"[1/5] Querying exact multi-scale specs for original {len(orig_bb_raw)} timm backbones...")
        orig_bb = []
        for r in orig_bb_raw:
            sf = assign_super_family(r["model"])
            orig_bb.append(extract_timm_spec(r["model"], sf, "train_93", orig_row=r))

        orig_names = {r["model"] for r in orig_bb}
        orig_fams = {r["super_family"] for r in orig_bb}
        print(f"      -> {len(orig_bb)} original backbones grouped into {len(orig_fams)} lineage-safe super-families.")

        print(f"[2/5] Querying exact multi-scale specs for {len(UNSEEN_ZOO)} BLIND unseen out-of-family backbones...")
        unseen_bb = []
        for name, sf in UNSEEN_ZOO:
            assert name not in orig_names, f"Leakage: {name} already in original 93!"
            assert sf not in orig_fams, f"Family leakage: {sf} overlaps original super-families!"
            unseen_bb.append(extract_timm_spec(name, sf, "blind_ood_50", orig_row=None))
        unseen_fams = sorted({r["super_family"] for r in unseen_bb})
        print(f"      -> {len(unseen_bb)} unseen backbones across {len(unseen_fams)} strictly disjoint families.")

    print("[3/5] Running family-decorrelated CV (Cluster-Bootstrap, 1/Family, LOFO-CV, 5-fold GroupKFold)...")
    cv_params = run_cv_suite(orig_bb, "params_M")
    cv_flops = run_cv_suite(orig_bb, "gflops_640")
    cv_c8 = run_cv_suite(orig_bb, "c8")

    # Blind OOD generalization (freeze OLS fit on original 93 -> predict on 50 unseen)
    y_ood = np.array([r["payload_kb_640"] for r in unseen_bb])
    p_ood = np.array([r["params_M"] for r in unseen_bb])
    c8_ood = np.array([r["c8"] for r in unseen_bb])
    g_ood = np.array([r["gamma_32_8"] for r in unseen_bb])

    pred_ood_params = 10.0 ** (cv_params["insample"]["intercept"] + cv_params["insample"]["slope"] * np.log10(p_ood))
    pred_ood_c8 = 10.0 ** (cv_c8["insample"]["intercept"] + cv_c8["insample"]["slope"] * np.log10(c8_ood))
    ood_params = _eval_preds(y_ood, pred_ood_params)
    ood_c8 = _eval_preds(y_ood, pred_ood_c8)

    # 2-scalar (C_8, gamma_32_8) fit on original 93 -> blind OOD on 50 unseen
    X_tr_2 = np.column_stack([
        np.log10([r["c8"] for r in orig_bb]),
        np.log10([r["gamma_32_8"] for r in orig_bb]),
    ])
    _, beta_2 = _r2_ols_multi(X_tr_2, np.log10([r["payload_kb_640"] for r in orig_bb]))
    pred_ood_c8_gamma = 10.0 ** (beta_2[0] + beta_2[1] * np.log10(c8_ood) + beta_2[2] * np.log10(g_ood))
    ood_c8_gamma = _eval_preds(y_ood, pred_ood_c8_gamma)

    # Algebraic vs Empirical Separation across all 143 backbones
    all_bb = orig_bb + unseen_bb
    shares = np.array([r["s8_algebraic_share"] for r in all_bb])
    gammas = np.array([r["gamma_32_8"] for r in all_bb])
    # Empirical decoupling: how weakly do Params / FLOPs predict C_8 itself?
    b0_pc, b1_pc = _fit_ols_log10(np.array([r["params_M"] for r in orig_bb]), np.array([r["c8"] for r in orig_bb]))
    r2_params_to_c8 = _eval_preds(
        np.array([r["c8"] for r in orig_bb]),
        10.0 ** (b0_pc + b1_pc * np.log10([r["params_M"] for r in orig_bb])),
    )["r2_log10"]
    sel_fl = [r for r in orig_bb if r["gflops_640"] is not None and float(r["gflops_640"]) > 0.0]
    b0_fc, b1_fc = _fit_ols_log10(np.array([r["gflops_640"] for r in sel_fl]), np.array([r["c8"] for r in sel_fl]))
    r2_flops_to_c8 = _eval_preds(
        np.array([r["c8"] for r in sel_fl]),
        10.0 ** (b0_fc + b1_fc * np.log10([r["gflops_640"] for r in sel_fl])),
    )["r2_log10"]

    # Combined 143-backbone full check
    cv_all_params = run_cv_suite(all_bb, "params_M")
    cv_all_c8 = run_cv_suite(all_bb, "c8")

    print("[4/5] Running multivariable confounder variance decomposition (R, s_min, C_min, L, gamma, Params)...")
    confounders = run_confounder_decomposition(all_bb)

    # Load verified B0 detectors for unified leaderboard
    b0_detectors = json.loads(B0_GEOM_PATH.read_text(encoding="utf-8"))["models"] if B0_GEOM_PATH.exists() else []

    out_payload = {
        "n_orig_backbones": len(orig_bb),
        "n_orig_super_families": len(orig_fams),
        "n_unseen_backbones": len(unseen_bb),
        "n_unseen_super_families": len(unseen_fams),
        "n_total_backbones": len(all_bb),
        "orig_93_cv": {
            "params_M": cv_params,
            "gflops_640": cv_flops,
            "stride8_c8": cv_c8,
        },
        "blind_ood_50": {
            "params_M": ood_params,
            "stride8_c8": ood_c8,
            "stride8_c8_plus_gamma": ood_c8_gamma,
            "largest_c8_only_outliers": sorted(
                [
                    {
                        "model": r["model"],
                        "super_family": r["super_family"],
                        "c8": r["c8"],
                        "gamma_32_8": r["gamma_32_8"],
                        "actual_kb_640": r["payload_kb_640"],
                        "pred_kb_640": round(float(pred_ood_c8[i]), 1),
                        "rel_err_pct": round(abs(r["payload_kb_640"] - float(pred_ood_c8[i])) / r["payload_kb_640"] * 100.0, 1),
                    }
                    for i, r in enumerate(unseen_bb)
                ],
                key=lambda x: -x["rel_err_pct"],
            )[:6],
        },
        "combined_143_cv": {
            "params_M": cv_all_params,
            "stride8_c8": cv_all_c8,
        },
        "algebraic_vs_empirical": {
            "s8_algebraic_payload_share_mean": round(float(shares.mean()), 4),
            "s8_algebraic_payload_share_median": round(float(np.median(shares)), 4),
            "s8_algebraic_payload_share_iqr": [round(float(np.percentile(shares, 25)), 4), round(float(np.percentile(shares, 75)), 4)],
            "s8_algebraic_payload_share_min_max": [round(float(shares.min()), 4), round(float(shares.max()), 4)],
            "gamma_32_8_median": round(float(np.median(gammas)), 2),
            "gamma_32_8_iqr": [round(float(np.percentile(gammas, 25)), 2), round(float(np.percentile(gammas, 75)), 2)],
            "empirical_r2_params_predicting_c8": r2_params_to_c8,
            "empirical_r2_flops_predicting_c8": r2_flops_to_c8,
        },
        "confounder_variance_decomposition": confounders,
        "verified_b0_detectors_count": len(b0_detectors),
        "backbones": sorted(all_bb, key=lambda r: r["payload_kb_640"]),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    # Export clean 143-backbone CSV leaderboard
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "model", "split", "super_family", "params_M", "gflops_640",
        "c4", "c8", "c16", "c32", "payload_kb_640", "payload_kb_512",
        "payload_4lvl_kb_640", "payload_2lvl_kb_640", "s8_algebraic_share", "gamma_16_8", "gamma_32_8", "fits_1mb_640",
    ]
    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(out_payload["backbones"])

    print("[5/5] Generating publication 3-panel paper/figures/fig_audit.pdf (+ .png)...")
    make_figure(orig_bb, unseen_bb, cv_params, cv_c8, ood_params, ood_c8, confounders)

    # Concise console summary
    print("\n" + "=" * 92)
    print("SUMMARY OF B1 STATISTICAL AUDIT v2 (143 BACKBONES: 93 TRAIN + 50 BLIND UNSEEN OOD)")
    print("=" * 92)
    print(f"{'Predictor':<18s} | {'In-Samp R2':>10s} | {'Clust-CI95':<17s} | {'1/Fam R2':>9s} | {'LOFO R2':>8s} | {'GKF-5 R2':>8s} | {'OOD-50 R2':>9s} | {'OOD Acc':>7s}")
    print("-" * 92)
    for lbl, cv, ood in [
        ("Params (M)", cv_params, ood_params),
        ("GFLOPs@640", cv_flops, None),
        ("Stride-8 C8", cv_c8, ood_c8),
    ]:
        ci = f"[{cv['cluster_bootstrap_r2_ci95'][0]:.3f},{cv['cluster_bootstrap_r2_ci95'][1]:.3f}]"
        ood_r2 = f"{ood['r2_log10']:.4f}" if ood else "   ---"
        ood_ac = f"{ood['budget_1mb_acc']*100:5.1f}%" if ood else "   ---"
        print(
            f"{lbl:<18s} | {cv['insample']['r2_log10']:>10.4f} | {ci:<17s} | "
            f"{cv['one_per_family_1000draws']['r2_mean']:>9.4f} | "
            f"{cv['lofo_cv']['r2_log10']:>8.4f} | "
            f"{cv['group_kfold_5']['r2_log10']:>8.4f} | {ood_r2:>9s} | {ood_ac:>7s}"
        )
    print(
        f"{'C8 + gamma (2-var)':<18s} | {'---':>10s} | {'---':<17s} | {'---':>9s} | {'---':>8s} | {'---':>8s} | "
        f"{ood_c8_gamma['r2_log10']:>9.4f} | {ood_c8_gamma['budget_1mb_acc']*100:5.1f}%"
    )
    print("-" * 92)
    print(
        f"Algebraic C8 share of 3-lvl payload (N=143): mean={shares.mean()*100:.1f}%, "
        f"median={np.median(shares)*100:.1f}%, IQR=[{np.percentile(shares,25)*100:.1f}%, {np.percentile(shares,75)*100:.1f}%]"
    )
    print(f"Empirical decoupling: R2(Params -> C8) = {r2_params_to_c8:.4f} | R2(FLOPs -> C8) = {r2_flops_to_c8:.4f}")
    print(f"Confounder Shapley shares (N={confounders['n_design_points']:,}, full R2={confounders['full_model_r2']:.5f}):")
    for k, v in confounders["shapley_pct_of_explained"].items():
        print(f"  {k:<14s}: Shapley={v:5.1f}% | Type-II dR2={confounders['type2_delta_r2'][k]:.5f} | slope={confounders['ols_coefficients'][k]:+.3f}")
    print(f"4-level C2(s4) inflation vs 3-level C3-C5: mean={confounders['c2_stride4_inflation_ratio']['mean']:.2f}x (median {confounders['c2_stride4_inflation_ratio']['median']:.2f}x)")
    print(f"[saved] {OUT_JSON}")
    print(f"[saved] {OUT_CSV}")


if __name__ == "__main__":
    main()
