"""Run only the pinned author's Figure 1 experiment with resumable seed pairs."""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import resource
from subprocess import check_output
import sys
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import traceback

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "upstream"
REPRO = UPSTREAM / "submissions/irl/experiments/conference_genpqr/repro"
COMMIT = "b1cc294487a95f3a588add1e3524ee690c7100e5"
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")

sys.path.insert(0, str(REPRO / "experiments"))
import run_paper_experiments as author
import numpy as np
import torch

SETTINGS = {
    200: author.MatchedSetting("low_sample_rare_anchor", 200, -1.0),
    1000: author.MatchedSetting("mid_sample_rare_anchor", 1000, -1.0),
    2500: author.MatchedSetting("high_sample_common_anchor", 2500, 0.0),
}
METHODS = ("GenPQR (AIRL, neural FQE)", "DeepPQR")
OBSERVED = ("states", "actions", "next_states", "dones", "g_values", "simulation_parameters")
STUDY = author.StudyConfig(seeds=tuple(range(100)))


def tick(previous: float, timings: dict, label: str) -> float:
    now = perf_counter()
    timings[label] = now - previous
    return now


def fit_gen(train, mu, config, policy):
    probabilities = np.clip(policy.predict_proba(train["states"]), author.EPS, 1.0)
    actions = train["actions"]
    pseudo_rewards = np.log(probabilities[np.arange(actions.size), actions]) - train["g_values"]
    return author.fit_fqe_neural(
        states=train["states"], actions=actions, rewards=pseudo_rewards,
        next_states=train["next_states"], dones=train["dones"],
        policy=author.FunctionPolicyAdapter(mu, config.n_actions),
        n_actions=config.n_actions, gamma=config.gamma, n_fqe_iters=8, epochs_per_iter=4,
    )


def fit_deep(train, config, policy):
    return author.fit_deeppqr_baseline(
        states=train["states"], actions=train["actions"], rewards=None,
        next_states=train["next_states"], dones=train["dones"],
        n_actions=config.n_actions, gamma=config.gamma, g_values=train["g_values"],
        behavior_policy=policy,
    )


def evaluate(test, predictions, policy, setting, seed, train, times):
    """Evaluate fixed predictions on the logged test actions using author metrics."""
    truth = test["normalized_reward_matrix"]
    if not np.allclose(truth[:, 0], 0, atol=1e-12, rtol=0):
        raise ValueError("Simulator violated zero-anchor normalization.")
    rows = []
    for method, prediction, method_time in zip(METHODS, predictions, times, strict=True):
        row = author._reward_metrics(method, prediction, test, policy, method_time, setting.label, seed)
        row = author._attach_counts(row, train)
        row.update(n_train_trajectories=setting.n_train_trajectories,
                   anchor_logit_shift=setting.anchor_logit_shift,
                   n_test_trajectories=STUDY.n_test_trajectories)
        if not all(math.isfinite(v) for v in row.values() if isinstance(v, float)):
            raise ValueError(f"Non-finite metrics for {method}.")
        rows.append(row)
    return rows


def run_pair(n_train, seed):
    setting = SETTINGS[n_train]
    timings = {}
    start = perf_counter()
    train_raw, test, mu, g, config = author._build_data(seed, n_train, setting.anchor_logit_shift, STUDY)
    train = {key: train_raw[key] for key in OBSERVED}
    del train_raw
    if test["config"].seed != config.seed + 10_000:
        raise ValueError("Expected independent test rollout seed.")
    if test["simulation_parameters"] is not train["simulation_parameters"]:
        raise ValueError("Training and test data must share the MDP parameters.")
    if train["states"].shape != (n_train * 10, 5) or test["states"].shape != (3000, 5):
        raise ValueError("Unexpected train/test shape.")
    t = tick(start, timings, "data_sec")
    torch.manual_seed(seed)
    policy = author._fit_airl(train, config)
    t = tick(t, timings, "airl_sec")
    q = fit_gen(train, mu, config, policy)
    t = tick(t, timings, "gen_fqe_sec")
    states, actions = test["states"], test["actions"]
    gen = author.recover_reward_and_continuation(policy, q, mu, g, states, actions, config.gamma)
    t = tick(t, timings, "gen_predict_sec")
    deep = fit_deep(train, config, policy)
    t = tick(t, timings, "deep_fit_sec")
    if deep.behavior_policy is not policy:
        raise ValueError("Expected the same fitted AIRL object.")
    deep_prediction = deep.full_q.predict_q(states, actions) - config.gamma * deep.reward_network.predict(states, actions)
    t = tick(t, timings, "deep_predict_sec")
    airl = timings["airl_sec"]
    rows = evaluate(test, (gen["reward"], deep_prediction), policy, setting, seed, train,
                    (airl + timings["gen_fqe_sec"] + timings["gen_predict_sec"],
                     airl + timings["deep_fit_sec"] + timings["deep_predict_sec"]))
    if np.max(np.abs(gen["reward_matrix"][:, 0])) != 0:
        raise ValueError("GenPQR violated the anchor normalization.")
    anchor = np.zeros_like(actions)
    deep_anchor = deep.full_q.predict_q(states, anchor) - config.gamma * deep.reward_network.predict(states, anchor)
    tick(t, timings, "evaluation_sec")
    timings["pair_sec"] = perf_counter() - start
    return {
        "seed": seed, "n_train_trajectories": n_train, "rows": rows, "timings": timings,
        "worker_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "deep_anchor_rmse": float(np.sqrt(np.mean(deep_anchor**2))),
        "completed_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }


def manifest():
    revision = check_output(["git", "-C", UPSTREAM, "rev-parse", "HEAD"], text=True).strip()
    if revision != COMMIT:
        raise ValueError(f"Upstream must be at {COMMIT}, got {revision}.")
    files = [Path(__file__), *REPRO.glob("*.py"), REPRO / "experiments/run_paper_experiments.py"]
    return {
        "upstream_commit": revision,
        "files_sha256": {
            str(p.relative_to(ROOT)): hashlib.sha256(
                p.read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest()
            for p in sorted(files)
        },
        "python": sys.version.split()[0], "torch": str(torch.__version__),
        "packages": {name: importlib.metadata.version(name)
                     for name in ("numpy", "pandas", "matplotlib", "lightgbm", "pytest", "scikit-learn")},
        "device": "cpu", "threads_per_worker": 1, "torch_seed": "replicate index",
        "regimes": {str(n): [s.label, s.anchor_logit_shift] for n, s in SETTINGS.items()},
    }


def atomic_json(path, payload):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def initialize_worker():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if author.fit_fqe_neural.__globals__["torch"] is not torch:
        raise RuntimeError("PyTorch FQE backend unavailable.")


def run(output, seeds, regimes, jobs):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_manifest = manifest()
        manifest_path = output / "manifest.json"
        if manifest_path.exists() and json.loads(manifest_path.read_text()) != run_manifest:
            raise ValueError("Checkpoint manifest differs from the current source or environment.")
        if not manifest_path.exists():
            atomic_json(manifest_path, run_manifest)
        work = {}
        for seed in seeds:
            for n in regimes:
                path = output / f"n{n}-s{seed:02}.json"
                if not path.exists():
                    work[n, seed] = path
                else:
                    pair = json.loads(path.read_text())
                    if (pair["n_train_trajectories"], pair["seed"]) != (n, seed):
                        raise ValueError(f"Invalid checkpoint identity in {path}.")
        print(f"Starting {len(work)} pending pairs with {jobs} workers", flush=True)
        if not work:
            return
        failures = 0
        start = perf_counter()
        with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("fork"),
                                 initializer=initialize_worker) as executor:
            futures = {executor.submit(run_pair, *key): (key, path) for key, path in work.items()}
            for future in as_completed(futures):
                (n, seed), path = futures[future]
                try:
                    pair = future.result()
                    atomic_json(path, pair)
                except Exception:
                    failures += 1
                    with (output / "failures.jsonl").open("a", encoding="utf-8") as log:
                        log.write(json.dumps({"seed": seed, "n_train_trajectories": n,
                                              "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
                                              "traceback": traceback.format_exc()}) + "\n")
                    print(f"Failed n={n} seed={seed:02}; see failures.jsonl", flush=True)
                    continue
                print(f"Saved n={n} seed={seed:02} in {pair['timings']['pair_sec']:.2f}s", flush=True)
        print(f"Finished in {perf_counter() - start:.1f}s with {failures} failures.", flush=True)
        if failures:
            raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/checkpoints")
    parser.add_argument("--seeds", nargs="+", type=int, choices=range(100), default=list(range(100)),
                        metavar="SEED")
    parser.add_argument("--regimes", nargs="+", type=int, choices=SETTINGS, default=list(SETTINGS))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, sorted(set(args.seeds)), tuple(dict.fromkeys(args.regimes)), args.jobs)
