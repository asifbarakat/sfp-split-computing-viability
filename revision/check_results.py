"""Validate saved intervals and matched packet statistics with NumPy alone."""
from pathlib import Path
import csv
import json
import numpy as np

root = Path(__file__).resolve().parent / "analysis"

def read(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))

def vector(rows, field):
    return np.array([float(r[field]) for r in rows])

for group in ("paired", "matched"):
    folder = root / group
    with (folder / "bootstrap_draws.csv").open() as f:
        names = next(f).strip().split(",")
        values = np.loadtxt(f, delimiter=",")
    rows = read(folder / "intervals.csv")
    assert values.shape == (2001, len(rows))
    for row in rows:
        if group == "paired":
            key = row["contrast"] + "_" + row["metric"]
            fields = ["observed", "lower", "upper"]
        else:
            key = "_".join(row[k] for k in ("dataset", "path", "metric"))
            fields = ["estimate", "low95", "high95"]
        x = values[:, names.index(key)]
        np.testing.assert_allclose([x[0], *np.quantile(x[1:], [.025, .975])],
                                   [float(row[k]) for k in fields], atol=1e-10, rtol=0)
    print(group, len(rows), "intervals verified")

m = root / "matched"
for domain, n in (("coco", 5000), ("vd", 1610)):
    records = read(m / (domain + "_images.csv"))
    assert len(records) == len({r["image"] for r in records}) == n
    for row in read(m / "wire.csv"):
        if row["dataset"] != domain:
            continue
        k = row["path"]
        x = vector(records, k + "_bytes") / 1024
        stats = [x.mean(), x.std(ddof=1), np.median(x), np.percentile(x, 95)]
        np.testing.assert_allclose(stats, [float(row[j]) for j in
            ("mean_KiB", "sd_KiB", "median_KiB", "p95_KiB")], rtol=1e-10)
    for row in read(m / "differences.csv"):
        if row["dataset"] != domain:
            continue
        a, b = row["path"].split("-")
        delta = vector(records, a + "_bytes") - vector(records, b + "_bytes")
        assert [int(row[k]) for k in ("smaller", "tied", "larger")] == [
            int((delta < 0).sum()), int((delta == 0).sum()), int((delta > 0).sum())]
        np.testing.assert_allclose(delta.mean()/1024, float(row["mean_difference_KiB"]))
    assert np.all(vector(records, "s4_uncoded_bytes") - vector(records, "ae_uncoded_bytes") == 1335)
    print(domain, n, "matched packet rows verified")
for row in read(m / "agreement.csv"):
    counts = [vector(records[:int(row["n"])], row["path"] + "_" + k).sum()
              for k in ("tp", "fp", "fn")]
    tp, fp, fn = counts
    np.testing.assert_allclose(2*tp / (2*tp+fp+fn),float(row["F1"]),rtol=1e-10)
print("VisDrone micro-F1 verified")

# Repeated fused-inference run on the same seed-42 subset.
root = Path(__file__).resolve().parent
archive = json.loads((root / "pi5_results/b2_tau0_vs_005_zstd.json").read_bytes())
packets = read(root / "evidence/threshold_packets.csv")
assert len(packets) == len({row["coco_image_id"] for row in packets}) == archive["n_images"]
for mode, stats in archive["modes"].items():
    sizes = vector(packets, mode) / 1024
    assert round(sizes.mean(), 2) == stats["wire_mean_kib"]
    assert round(sizes.std(ddof=1), 2) == stats["wire_sd_kib"]
for bits in ("4bpc", "6bpc"):
    smaller = vector(packets, bits+"_tau005") < vector(packets, bits+"_tau000")
    assert smaller.sum() == archive["paired_wire_diff_kib"][bits+"_smaller_count"]
print("Threshold comparison verified on 500 matched packet rows")
