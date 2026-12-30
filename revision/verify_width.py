"""Recompute the two-predictor row from archived backbone geometry."""
import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent / "pi5_results"
rows = json.loads((root / "audit_v2_results.json").read_bytes())["backbones"]
train = [i for i, row in enumerate(rows) if row["split"] == "train_93"]
test = sorted(set(range(len(rows))) - set(train))
groups = {}
for i in train:
    groups.setdefault(rows[i]["super_family"], []).append(i)
families = sorted(groups)
assert (len(train), len(test), len(groups)) == (93, 50, 22)
X = np.array([[1, np.log10(r["c8"]), np.log10(r["c32"]/r["c8"])] for r in rows])
y = np.log10([r["payload_kb_640"] for r in rows])


def predict(a, b):
    return X[b] @ np.linalg.lstsq(X[a], y[a], rcond=None)[0]


def score(indices, predictions=None):
    actual = y[indices]
    if predictions is None:
        predictions = predict(indices, indices)
    return 1 - np.sum((actual-predictions)**2)/np.sum((actual-actual.mean())**2)


def cv(folds):
    predictions = np.full_like(y, np.nan)
    for fold in folds:
        rest = sorted(set(train) - set(fold))
        predictions[fold] = predict(rest, fold)
    return score(train, predictions[train])


rng = np.random.default_rng(42)
cluster = [score([i for f in rng.choice(families, len(families)) for i in groups[f]])
           for _ in range(2000)]
one = [score([rng.choice(groups[f]) for f in families]) for _ in range(1000)]
bins = [[] for _ in range(5)]
for f in sorted(families, key=lambda f: (-len(groups[f]), f)):
    min(bins, key=len).extend(groups[f])
pred = predict(train, test)
cut = np.log10(1024)
numbers = [score(train), *np.percentile(cluster, [2.5, 97.5]), np.mean(one),
           cv(groups.values()), cv(bins), score(test, pred),
           100*np.mean((pred <= cut) == (y[test] <= cut)),
           100*np.median(np.abs(10**(pred-y[test])-1))]
print("In-sample, cluster limits, one/family, LOFO, grouped, comparison, accuracy %, median APE %")
print(np.array(numbers))

ref = json.loads((root / "b2_tau0_vs_005_zstd.json").read_bytes())["c8_plus_gamma_cv"]
expected = [ref["in_sample_r2"], *ref["cluster_ci95"], ref["one_per_family_r2_mean"],
            ref["lofo_r2"], ref["gkf5_r2"], ref["blind_ood_r2"], ref["ood_1mib_acc_pct"]]
for value, target, digits in zip(numbers, expected, [5, 4, 4, 4, 5, 5, 5, 1]):
    assert round(float(value), digits) == target
assert round(float(numbers[-1]), 2) == 0.92
