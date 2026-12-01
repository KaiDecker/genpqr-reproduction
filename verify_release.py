"""Verify the frozen public evidence without rerunning the formal experiment."""

import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

import run_experiment1 as runner


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
METRICS = ("reward_mse", "reward_correlation", "elapsed_sec")


def verify():
    frozen = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    assert frozen["checkpoint_manifest"] == runner.manifest(), "Source or environment mismatch"
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
    with (RESULTS / "per_seed_results.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    expected_names = {f"n{n}-s{s:02}.json" for n in runner.SETTINGS for s in range(100)}
    assert {p.name for p in (RESULTS / "full").glob("n*-s*.json")} == expected_names
    pairs = {}
    for name in sorted(expected_names):
        pair = json.loads((RESULTS / "full" / name).read_text(encoding="utf-8"))
        n = pair["n_train_trajectories"]
        seed = pair["seed"]
        assert name == f"n{n}-s{seed:02}.json"
        assert len(pair["rows"]) == 2 and pair["timings"]["pair_sec"] > 0
        by_method = {r["method"]: r for r in pair["rows"]}
        assert set(by_method) == set(runner.METHODS)
        assert len({r["train_anchor_count"] for r in by_method.values()}) == 1
        setting = runner.SETTINGS[n]
        for method, row in by_method.items():
            assert row["seed"] == seed and row["n_train_trajectories"] == n
            assert row["setting"] == setting.label
            assert row["anchor_logit_shift"] == setting.anchor_logit_shift
            assert row["n_test_trajectories"] == 300
            assert row["train_transition_count"] == n * 10
            assert row["train_anchor_fraction"] == row["train_anchor_count"] / (n * 10)
            assert all(math.isfinite(row[m]) for m in METRICS)
            pairs[n, seed, method] = row
    assert len(rows) == len(pairs) == frozen["result_rows"] == 600
    assert len(frozen["summary"]) == 6 and frozen["pairs_per_setting"] == 100
    for row in rows:
        key = (int(row["n_train_trajectories"]), int(float(row["seed"])), row["method"])
        expected = pairs[key]
        assert row == {k: str(v) for k, v in expected.items()}, key
    assert len({(r["n_train_trajectories"], r["seed"], r["method"]) for r in rows}) == 600
    mse = {}
    for group in frozen["summary"]:
        n, method = group["n_train_trajectories"], group["method"]
        for metric in METRICS:
            values = [pairs[n, s, method][metric] for s in range(100)]
            mean = statistics.mean(values)
            half = 1.96 * statistics.stdev(values) / 10
            expected = group["metrics"][metric]
            assert math.isclose(mean, expected["mean"], abs_tol=1e-12)
            assert math.isclose(half, expected["ci95_half_width"], abs_tol=1e-12)
            if metric == "reward_mse":
                mse[n, method] = mean, half
    gen, deep = runner.METHODS
    for n, rounded_ratio in ((200, 2.73), (1000, 1.78)):
        g, g_ci = mse[n, gen]
        d, d_ci = mse[n, deep]
        assert g + g_ci < d - d_ci
        assert round(d / g, 2) == rounded_ratio
        assert n != 200 or d / g >= 1.5
        print(f"{n} trajectories: DeepPQR/GenPQR MSE = {d / g:.2f}")
    print("Verified 300 paired checkpoints, 600 CSV rows and all six method summaries.")
    print("Verified under the pinned implementation in both specified rare-anchor regimes.")


if __name__ == "__main__":
    verify()
