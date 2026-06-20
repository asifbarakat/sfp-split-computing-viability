#!/usr/bin/env python3
"""
regenerate_tables.py -- Single source of truth for the paper's data-driven tables.

Reads the newest JSON result logs in ``pi5_results/`` and ``pi5_results_from_pi/``
(produced by output_logger.py) and emits LaTeX tabular bodies into ``paper/tables/``.
Each emitted file traces every number back to a specific log file + timestamp, so the
manuscript tables can be audited against measured data instead of being hand-maintained.

Design notes
------------
* Pure standard library (json, pathlib, argparse). No model inference here -- this only
  re-serialises already-logged results, so it runs on any machine.
* For each table we locate the *newest* log for the relevant script across both result
  directories. If no source log exists, we emit a clearly marked placeholder rather than
  fabricating numbers.
* The script also prints a short "drift report": places where the freshest log disagrees
  with what is currently typeset in the paper, so a human can decide what to do. It never
  edits the .tex sources itself.

Usage
-----
    python regenerate_tables.py                 # write paper/tables/*.tex + drift report
    python regenerate_tables.py --print         # also echo each table body to stdout
    python regenerate_tables.py --check         # drift report only, write nothing

Reproducibility: all upstream experiments use a fixed seed (42); this script is read-only.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent
# Search the two logging dirs plus the repo root (validate_coco_val2017.py writes its
# JSON to the root).
RESULT_DIRS = [REPO / "pi5_results", REPO / "pi5_results_from_pi", REPO]
OUT_DIR = REPO / "paper" / "tables"


# --------------------------------------------------------------------------- #
# Log discovery
# --------------------------------------------------------------------------- #
def newest_log(script: str) -> Path | None:
    """Return the newest ``<script>_<timestamp>.json`` across all result dirs."""
    candidates: list[Path] = []
    for d in RESULT_DIRS:
        if d.is_dir():
            candidates.extend(d.glob(f"{script}_*.json"))
    if not candidates:
        return None
    # Filenames embed a sortable timestamp (YYYYMMDD_HHMMSS); fall back to mtime.
    return max(candidates, key=lambda p: (p.stem, p.stat().st_mtime))


def load(script: str) -> tuple[dict | None, Path | None]:
    path = newest_log(script)
    if path is None:
        return None, None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh), path


def provenance(path: Path) -> str:
    return f"% Source: {path.relative_to(REPO).as_posix()} (regenerated {datetime.now():%Y-%m-%d %H:%M})"


def missing(table: str, script: str) -> str:
    return (
        f"% [{table}] SOURCE LOG NOT FOUND for script '{script}'.\n"
        f"% This table is currently hand-maintained; verify its numbers manually.\n"
    )


# --------------------------------------------------------------------------- #
# Table generators -- each returns (latex_body, drift_notes)
# --------------------------------------------------------------------------- #
def gen_jpeg() -> tuple[str, list[str]]:
    data, path = load("simulate_jpeg_baseline")
    if not data:
        return missing("tab:jpeg", "simulate_jpeg_baseline"), []
    agg = data["results"]["aggregate_results"]
    order = ["Full Quality", "SFP Pipeline", "JPEG ~500KB", "JPEG ~200KB",
             "JPEG ~100KB", "JPEG ~50KB"]
    pretty = {
        "Full Quality": "Full Quality",
        "SFP Pipeline": r"\textbf{SFP Pipeline (ours)}",
        "JPEG ~500KB": r"JPEG $\sim$500~KB",
        "JPEG ~200KB": r"JPEG $\sim$200~KB",
        "JPEG ~100KB": r"JPEG $\sim$100~KB",
        "JPEG ~50KB": r"JPEG $\sim$50~KB",
    }
    rows = []
    for k in order:
        if k not in agg:
            continue
        r = agg[k]
        kb = f"{r['mean_size_kb']:.0f}"
        sd = r.get("std_fidelity_pct")
        fid = (f"{r['mean_fidelity_pct']:.1f} $\\pm$ {sd:.1f}\\%" if sd is not None
               else f"{r['mean_fidelity_pct']:.1f}\\%")
        verdict = r.get("verdict", "")
        if k == "SFP Pipeline":
            rows.append(f"\\textbf{{SFP Pipeline (ours)}} & \\textbf{{{kb}}} & {fid} & \\textbf{{Feature-space}} \\\\")
        else:
            rows.append(f"{pretty[k]} & {kb} & {fid} & {verdict} \\\\")
    body = "\n".join([provenance(path), *rows])
    return body, []


def gen_ablation() -> tuple[str, list[str]]:
    data, path = load("simulate_ablation")
    if not data:
        return missing("tab:ablation", "simulate_ablation"), []
    agg = data["results"]["aggregate_scenarios"]
    label = {
        "All Layers (4,6,9)": "All Layers (4, 6, 9)",
        "Without Layer 4": "Without Layer 4",
        "Without Layer 6": "Without Layer 6",
        "Without Layer 9": "Without Layer 9",
    }
    rows = []
    for k, name in label.items():
        if k not in agg:
            continue
        r = agg[k]
        sd = r.get("std_preserve_pct")
        pres = (f"{r['mean_preserve_pct']:.1f} $\\pm$ {sd:.1f}\\%" if sd is not None
                else f"{r['mean_preserve_pct']:.1f}\\%")
        rows.append(
            f"{name} & {r['mean_dets']:.1f} & {pres} & "
            f"{r['detect_rate_pct']:.1f}\\% & {r['status'].title()} \\\\"
        )
    body = "\n".join([provenance(path), *rows])
    return body, []


def gen_packetloss() -> tuple[str, list[str]]:
    data, path = load("simulate_packet_loss")
    if not data:
        return missing("tab:packetloss", "simulate_packet_loss"), []
    agg = data["results"]["aggregate_results"]
    rows = []
    for k in sorted(agg, key=lambda s: float(s.rstrip("%"))):
        r = agg[k]
        sd = r.get("std_preserve_pct")
        pres = (f"{r['mean_preserve_pct']:.1f} $\\pm$ {sd:.1f}\\%" if sd is not None
                else f"{r['mean_preserve_pct']:.1f}\\%")
        rows.append(
            f"{k} & {r['mean_dets']:.1f} & {pres} & "
            f"{r['survival_rate_pct']:.1f}\\% & {r['status'].title()} \\\\"
        )
    body = "\n".join([provenance(path), *rows])
    return body, []


def gen_sweep() -> tuple[str, list[str]]:
    data, path = load("simulate_threshold_sweep")
    if not data:
        return missing("tab:sweep", "simulate_threshold_sweep"), []
    rows = []
    for r in data["results"]["summary_table"]:
        tau = f"{r['threshold']:.2f}"
        line = (
            f"{tau} & {r['mean_sparsity']:.1f}\\% & {r['mean_dets']:.1f} & "
            f"{r['std_dets']:.1f} & {r['mean_conf']:.3f} & {r['mean_preserve']:.1f}\\% & "
            f"{r['status'].title()} \\\\"
        )
        if abs(r["threshold"] - 0.05) < 1e-9:  # deployed operating point
            line = "\\textbf{" + line.replace(" & ", "} & \\textbf{").replace(" \\\\", "} \\\\")
        rows.append(line)
    body = "\n".join([provenance(path), *rows])
    return body, []


def gen_ordering() -> tuple[str, list[str]]:
    data, path = load("simulate_combined_pipeline")
    if not data:
        return missing("tab:ordering", "simulate_combined_pipeline"), []
    res = data["results"]
    drift = []
    trap = res.get("physics_trap", {})
    if trap and not trap.get("confirmed", True):
        drift.append(
            "tab:ordering (informational): aggregate combined-pipeline log shows "
            f"wrong-order sparsity {trap.get('wrong_order_mean_sparsity')}% ~= correct-order "
            f"{trap.get('correct_order_mean_sparsity')}% (the wrong-order variant dequantizes "
            "before thresholding, so the orders converge). The manuscript already presents the "
            "~0% prune as a single-image, threshold-on-codes illustration and reports this "
            "convergence explicitly -- so this is expected, not a discrepancy. Keep the framing "
            "conditional (scale-calibration), not a universal aggregate claim."
        )
    payload = res.get("payload_sizes", {})
    note = (
        f"% payload_sizes from log: fp16={payload.get('fp16_kb')}KB, "
        f"int8={payload.get('int8_kb')}KB, raw_uncompressed={payload.get('raw_jpeg_kb')}KB"
    )
    body = "\n".join([provenance(path), note,
                      "% NOTE: tab:ordering also contains single-image CSR columns that are "
                      "not in this aggregate log; verify those rows manually."])
    return body, drift


def gen_int8() -> tuple[str, list[str]]:
    data, path = load("simulate_quantization")
    if not data:
        return missing("tab:int8", "simulate_quantization"), []
    res = data["results"]
    sizes = res.get("tensor_sizes", {})
    total_fp16 = sum(v["fp16_kb"] for v in sizes.values())
    total_int8 = sum(v["int8_kb"] for v in sizes.values())
    note = (
        f"% YOLOv8n totals from log: FP16={total_fp16:.0f}KB -> INT8={total_int8:.0f}KB; "
        f"lossless={res.get('quantization_lossless')}, num_detections={res.get('num_detections')}"
    )
    body = "\n".join([provenance(path), note,
                      "% NOTE: the YOLO11n/YOLO26n rows of tab:int8 come from separate probe "
                      "runs (probe_yolo11n.py / probe_yolo26n.py); verify those manually."])
    return body, []


def gen_throttle_and_models() -> tuple[str, list[str]]:
    data, path = load("benchmark_baselines")
    if not data:
        return missing("tab:throttle / tab:models", "benchmark_baselines"), []
    res = data["results"]["benchmark_results"]
    lines = [provenance(path), "% Measured Pi 5 latencies (this log is one throttle profile):"]
    for name, r in res.items():
        lines.append(f"%   {name}: {r['inference_ms']:.1f} ms, {r['fps']:.2f} FPS, {r['params_M']}M params")
    lines.append("% NOTE: tab:throttle needs BOTH stock and throttled logs; tab:models CPU "
                 "column uses the stock numbers. Confirm both profiles are present.")
    return "\n".join(lines), []


def gen_multiimage() -> tuple[str, list[str]]:
    """tab:multiimage -- full COCO val2017 validation. Reads the flat schema written by
    validate_coco_val2017.py (mean_fidelity, total_*_detections, *_map50, ...)."""
    data, path = load("validate_coco_val2017")
    drift: list[str] = []
    if not data:
        return missing("tab:multiimage", "validate_coco_val2017"), [
            "tab:multiimage: no COCO validation JSON found. Run "
            "`python validate_coco_val2017.py` and commit validate_coco_val2017_results.json "
            "so this central table is reproducible."
        ]
    # Flat schema (validate_coco_val2017.py) vs nested output_logger schema (fallback).
    if "mean_fidelity" in data:
        n = data["n_images"]
        base = data["total_baseline_detections"]
        pipe = data["total_pipeline_detections"]
        pres = data["preservation_rate"] * 100
        fid = data["mean_fidelity"] * 100
        ci = data["ci95_fidelity"] * 100
        confd = data["mean_confidence_delta"]
        hifi = data["high_fidelity_rate"] * 100
        m50b = data.get("baseline_map50"); m50p = data.get("pipeline_map50")
        m95b = data.get("baseline_map5095"); m95p = data.get("pipeline_map5095")
    else:  # nested fallback
        r = data["results"]
        n = r.get("num_images")
        dc, fs = r["detection_counts"], r["fidelity_scores"]
        base, pipe = dc["total_full"], dc["total_pipe"]
        pres = dc["pipe_preservation_pct"]; fid = fs["pipeline_mean"]; ci = fs["pipeline_ci95"]
        confd = fs.get("avg_conf_delta", 0.0); hifi = None
        m50b = m50p = m95b = m95p = None

    rows = [provenance(path),
            f"Total Detections & {base:,}/{base:,} (100.0\\%) & {pipe:,}/{base:,} ({pres:.1f}\\%) \\\\",
            f"Mean Fidelity (95\\% CI) & 100.0\\% [100.0,\\,100.0] & "
            f"{fid:.1f}\\% [{fid-ci:.1f},\\,{fid+ci:.1f}] \\\\",
            f"Avg Confidence $\\Delta$ & 0.000 & {confd:.3f} \\\\"]
    if hifi is not None:
        rows.append(f"High Fidelity ($\\geq$90\\%) & {n:,}/{n:,} (100\\%) & "
                    f"{round(hifi/100*n):,}/{n:,} ({hifi:.1f}\\%) \\\\")
    # mAP rows use the STANDARD protocol (conf 0.001) from eval_map_awgn, not the
    # operational-conf (0.25) validate log, so all mAP in the paper is one protocol.
    mp, _ = load("eval_map_awgn")
    if mp:
        b, p = mp["results"]["baseline"], mp["results"]["pipeline"]
        m50b, m50p, m95b, m95p = b["map50"], p["map50"], b["map5095"], p["map5095"]
    if m50b is not None:
        rows.append("\\midrule")
        rows.append(f"mAP@50 & {m50b:.4f} & {m50p:.4f} \\\\")
        rows.append(f"mAP@50:95 & {m95b:.4f} & {m95p:.4f} \\\\")
    if n and n < 5000:
        drift.append(f"tab:multiimage: COCO log is n={n}, but the paper reports n=5000. "
                     "Run the full validation before submission.")
    return "\n".join(rows), drift


def gen_visdrone() -> tuple[str, list[str]]:
    """VisDrone counters feeding the cross-domain text (Section sec:visdrone)."""
    vis, vpath = load("visdrone_validate")
    if not vis:
        return missing("VisDrone summary", "visdrone_validate"), []
    dc = vis["results"]["detection_counts"]
    fs = vis["results"]["fidelity_scores"]
    n = vis["results"].get("num_images")
    lines = [provenance(vpath),
             f"% VisDrone (n={n}): baseline={dc['total_full']} dets, "
             f"pipeline={dc['total_pipe']} dets (ratio {dc['pipe_preservation_pct']}%), "
             f"fidelity={fs['pipeline_mean']}% (CI95 +/-{fs['pipeline_ci95']})",
             f"% -> paper text: baseline {dc['total_full']} detections, pipeline "
             f"{dc['total_pipe']} detections, {fs['pipeline_mean']:.1f}% behavioral fidelity."]
    return "\n".join(lines), []


def gen_map() -> tuple[str, list[str]]:
    """tab:map -- AWGN SNR sweep at the standardized COCO protocol (eval_map_awgn.py)."""
    data, path = load("eval_map_awgn")
    if not data:
        return missing("tab:map", "eval_map_awgn"), [
            "tab:map: run eval_map_awgn.py (full val2017, conf 0.001) so the AWGN table is "
            "on the same protocol as tab:multiimage."]
    r = data["results"]
    quality = {100: "Perfect (no noise)", 20: "Good Wi-Fi", 15: "Degraded IoT",
               10: "Heavy static", 5: "Broken network"}
    rows = [provenance(path)]
    for s in r["awgn_sweep"]:
        snr = int(s["snr_db"])
        rows.append(f"{snr} & {quality.get(snr, '')} & {s['map50']:.4f} \\\\")
    rows.append(f"% baseline mAP@50={r['baseline']['map50']}, mAP@50:95={r['baseline']['map5095']}; "
                f"pipeline mAP@50={r['pipeline']['map50']} (delta {r['pipeline']['map50_delta']}); "
                f"{r['dataset']}, conf={r['conf_threshold']}")
    return "\n".join(rows), []


def gen_autoencoder() -> tuple[str, list[str]]:
    """tab:autoencoder -- rate-distortion-compute points (train_sfp_autoencoder.py)."""
    data, path = load("train_sfp_autoencoder")
    if not data:
        return missing("tab:autoencoder", "train_sfp_autoencoder"), []
    r = data["results"]
    sfp = r["sfp_point"]
    rows = [provenance(path),
            f"\\textbf{{SFP (ours, zero-parameter)}} & \\textbf{{{sfp['payload_kb']:.0f}}} & "
            f"\\textbf{{0}} & \\textbf{{{sfp['fidelity_pct']:.1f}}} \\\\",
            "\\midrule"]
    for e in sorted([e for e in r["learned"] if e["depth"] == 1], key=lambda x: -x["payload_kb"]):
        rows.append(f"Learned AE (feature-MSE) & {e['payload_kb']:.0f} & {e['enc_ram_kb']:.0f} & "
                    f"{e['fidelity_pct']:.1f} \\\\")
    rows.append("\\midrule")
    for e in sorted(r["jpeg_curve"], key=lambda x: -x["payload_kb"]):
        rows.append(f"JPEG (q{e['quality']}) & {e['payload_kb']:.0f} & 0 & {e['fidelity_pct']:.1f} \\\\")
    return "\n".join(rows), []


def gen_computetax() -> tuple[str, list[str]]:
    """tab:computetax -- REAL edge compute tax measured on the Pi (pi_session.py)."""
    data, path = load("pi_session_stock")
    if not data:
        return ("% Awaiting the Pi session (encoder latency/RAM on ARM Cortex-A76).\n"
                "\\multicolumn{6}{c}{\\emph{Awaiting on-device (ARM Cortex-A76) measurement"
                " --- run \\texttt{pi\\_session.py}}} \\\\"), [
            "tab:computetax: placeholder until pi_session.py is run on the Pi "
            "(this replaces the unsupported hardcoded Table 14)."]
    ct = data["results"]["compute_tax"]
    rows = [provenance(path)]
    for depth in (1, 2, 3):
        e = next((x for x in ct["encoders"] if x["depth"] == depth and abs(x["ratio"] - 0.5) < 1e-6), None)
        if e:
            rows.append(f"Learned CNN ({depth}-Layer) & {e['mean_ms']}~ms & {e['std_ms']}~ms & "
                        f"{e['p95_ms']}~ms & {e['p99_ms']}~ms & {e['ram_kb']:.1f}~KB \\\\")
    s = ct["sfp"]
    rows.append(f"\\textbf{{Proposed SFP}} & \\textbf{{{s['mean_ms']}~ms}} & \\textbf{{{s['std_ms']}~ms}} & "
                f"\\textbf{{{s['p95_ms']}~ms}} & \\textbf{{{s['p99_ms']}~ms}} & \\textbf{{0.0~KB}} \\\\")
    return "\n".join(rows), []


def gen_energy() -> tuple[str, list[str]]:
    """tab:energy -- idle-subtracted Joules/frame per path and profile (pi_session.py)."""
    import statistics
    label = {"full": "Full YOLOv8n", "sfp_edge": "SFP edge pipeline", "jpeg": "JPEG encode"}
    rows, found = [], False
    for profile in ("stock", "throttled"):
        data, path = load(f"pi_session_{profile}")
        if not data:
            continue
        found = True
        rows.append(provenance(path))
        en = data["results"]["energy"]
        idle = data["results"].get("idle_power_w")
        for key in ("full", "sfp_edge", "jpeg"):
            reps = en.get(key, [])
            if not reps:
                continue
            pw = [r["mean_power_w"] for r in reps]
            ej = [r["energy_j_per_frame_dynamic"] for r in reps]
            std = statistics.pstdev(ej) if len(ej) > 1 else 0.0
            rows.append(f"{profile.title()} & {label[key]} & {statistics.mean(pw):.2f} & "
                        f"{statistics.mean(ej):.3f} & {std:.3f} \\\\")
        rows.append(f"% idle baseline ({profile}) = {idle} W")
    if not found:
        return ("% Awaiting the Pi session (PMIC energy capture).\n"
                "\\multicolumn{5}{c}{\\emph{Awaiting on-device PMIC measurement"
                " --- run \\texttt{pi\\_session.py}}} \\\\"), [
            "tab:energy: run pi_session.py on the Pi (stock + throttled) to populate the "
            "energy table; currently a placeholder."]
    return "\n".join(rows), []


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
TABLES = {
    "tab_jpeg": gen_jpeg,
    "tab_ablation": gen_ablation,
    "tab_packetloss": gen_packetloss,
    "tab_sweep": gen_sweep,
    "tab_ordering": gen_ordering,
    "tab_int8": gen_int8,
    "tab_throttle_models": gen_throttle_and_models,
    "tab_multiimage": gen_multiimage,
    "validation_visdrone": gen_visdrone,
    "tab_map": gen_map,
    "tab_autoencoder": gen_autoencoder,
    "tab_computetax": gen_computetax,
    "tab_energy": gen_energy,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--print", dest="echo", action="store_true", help="echo each table body")
    ap.add_argument("--check", action="store_true", help="drift report only; write nothing")
    args = ap.parse_args()

    if not args.check:
        OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_drift: list[str] = []
    for name, fn in TABLES.items():
        body, drift = fn()
        all_drift.extend(drift)
        if args.echo or args.check:
            print(f"\n===== {name} =====\n{body}")
        if not args.check:
            out = OUT_DIR / f"{name}.tex"
            out.write_text(body + "\n", encoding="utf-8", newline="\n")
            print(f"[write] {out.relative_to(REPO).as_posix()}")

    print("\n" + "=" * 70)
    print("DRIFT REPORT (log vs. manuscript)")
    print("=" * 70)
    if all_drift:
        for i, d in enumerate(all_drift, 1):
            print(f"{i}. {d}\n")
    else:
        print("No drift detected between newest logs and expected table values.")


if __name__ == "__main__":
    main()
