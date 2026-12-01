"""Validate paired checkpoints and write seed-level and aggregate experiment tables."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
RUNS = {
    "200": ("low_sample_rare_anchor", 200, -1.0),
    "1000": ("mid_sample_rare_anchor", 1000, -1.0),
    "2500": ("high_sample_common_anchor", 2500, 0.0),
}
METHODS = ("GenPQR (AIRL, neural FQE)", "DeepPQR")


def ci(values: list[float]) -> tuple[float, float, float]:
    data = np.asarray(values, dtype=float)
    mean = float(np.mean(data))
    standard_error = float(np.std(data, ddof=1) / math.sqrt(len(data)))
    return mean, standard_error, 1.96 * standard_error


def summarize(output: Path, expected_seeds: set[int], destination: Path) -> None:
    results_summary.clear()
    contrasts.clear()
    pairs = []
    failures_path = output / "failures.jsonl"
    if failures_path.exists() and failures_path.stat().st_size:
        print(f"Historical failures are preserved in {failures_path}", file=sys.stderr)

    for name, (label, n_train, shift) in RUNS.items():
        by_seed: dict[int, dict[str, dict]] = {}
        for seed in sorted(expected_seeds):
            path = output / f"n{n_train}-s{seed:02}.json"
            if not path.is_file():
                raise SystemExit(f"Missing checkpoint {path}")
            pair = json.loads(path.read_text(encoding="utf-8"))
            if (pair["seed"], pair["n_train_trajectories"]) != (seed, n_train):
                raise SystemExit(f"Checkpoint identity mismatch {path}")
            if pair["timings"]["pair_sec"] <= 0 or len(pair["rows"]) != 2:
                raise SystemExit(f"Incomplete pair {path}")
            methods = {row["method"]: row for row in pair["rows"]}
            if set(methods) != set(METHODS):
                raise SystemExit(f"Expected matched methods in {path}")
            if not math.isclose(methods[METHODS[0]]["train_anchor_count"],
                                methods[METHODS[1]]["train_anchor_count"]):
                raise SystemExit(f"Unmatched training data in {path}")
            for row in pair["rows"]:
                if row["n_test_trajectories"] != 300 or row["anchor_logit_shift"] != shift:
                    raise SystemExit(f"Protocol mismatch in {path}")
                if not all(math.isfinite(row[key]) for key in
                           ("reward_mse", "reward_correlation", "elapsed_sec")):
                    raise SystemExit(f"Non-finite result in {path}")
                pairs.append(row)
            by_seed[seed] = methods

        setting_rows = {}
        for method in METHODS:
            subset = [by_seed[seed][method] for seed in sorted(expected_seeds)]
            anchor_counts = [row["train_anchor_count"] for row in subset]
            anchor_fracs = [row["train_anchor_fraction"] for row in subset]
            metrics = {}
            for metric in ("reward_mse", "reward_correlation", "elapsed_sec"):
                mean, se, half = ci([row[metric] for row in subset])
                metrics[metric] = {"mean": mean, "se": se, "ci95_half_width": half}
            metrics["anchor_count"] = {"mean": float(np.mean(anchor_counts)),
                                       "sd": float(np.std(anchor_counts, ddof=1))}
            metrics["anchor_fraction"] = {"mean": float(np.mean(anchor_fracs)),
                                          "sd": float(np.std(anchor_fracs, ddof=1))}
            record = {}
            record.update(setting=label, n_train_trajectories=n_train,
                          anchor_logit_shift=shift, method=method,
                          seed_count=len(expected_seeds), metrics=metrics)
            setting_rows[method] = record
        results_summary.extend(setting_rows[method] for method in METHODS)

        gen = [by_seed[seed][METHODS[0]]["reward_mse"] for seed in sorted(expected_seeds)]
        deep = [by_seed[seed][METHODS[1]]["reward_mse"] for seed in sorted(expected_seeds)]
        delta_mean, delta_se, delta_half = ci([b - a for a, b in zip(gen, deep, strict=True)])
        gen_mean = float(np.mean(gen))
        deep_mean = float(np.mean(deep))
        contrasts.append({
            "setting": label, "genpqr_mse_mean": gen_mean, "deeppqr_mse_mean": deep_mean,
            "deeppqr_to_genpqr_mean_ratio": deep_mean / gen_mean,
            "paired_deeppqr_minus_genpqr_mse": {
                "mean": delta_mean, "se": delta_se, "ci95_half_width": delta_half
            },
        })

    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "per_seed_results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=pairs[0].keys())
        writer.writeheader()
        writer.writerows(pairs)
    output_summary = {
        "checkpoint_manifest": json.loads((output / "manifest.json").read_text(encoding="utf-8")),
        "seed_range": [min(expected_seeds), max(expected_seeds)],
        "pairs_per_setting": len(expected_seeds),
        "result_rows": len(pairs),
        "summary": results_summary,
        "paired_mse_contrasts": contrasts,
    }
    (destination / "summary.json").write_text(
        json.dumps(output_summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (destination / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        flat = []
        for row in results_summary:
            record = {key: value for key, value in row.items() if key != "metrics"}
            for metric, values in row["metrics"].items():
                for stat, value in values.items():
                    record[f"{metric}_{stat}"] = value
            flat.append(record)
        writer = csv.DictWriter(stream, fieldnames=flat[0].keys())
        writer.writeheader()
        writer.writerows(flat)
    print(f"Validated {len(expected_seeds)} pairs per setting and {len(pairs)} method rows.")


results_summary: list[dict] = []
contrasts: list[dict] = []

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "results/full")
    parser.add_argument("--destination", type=Path, default=ROOT / "results")
    parser.add_argument("--seed-count", type=int, default=100)
    arguments = parser.parse_args()
    summarize(arguments.checkpoints, set(range(arguments.seed_count)), arguments.destination)
