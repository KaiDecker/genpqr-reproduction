# GenPQR Figure 1 Experiment 1 reproduction

## Verdict

**Verified for the two prespecified rare-anchor regimes.** Under the final protocol's rule, GenPQR's reward-MSE 95% confidence interval is entirely below DeepPQR's in both settings. At 200 training trajectories, DeepPQR's mean MSE is 2.73 times GenPQR's, above the 1.5 threshold. The 2500-trajectory common-anchor setting is reported as specified and is descriptive.

The complete run contains 100 matched seeds in each regime, 300 pairs and 600 method results. The CPU run finished in 4,323 seconds (72 minutes 3 seconds) with zero experiment failures and no paid compute. The author-provided six-test suite passed after installing its undeclared scikit-learn dependency.

## Results

Values are seed-level mean ± normal-approximation 95% confidence-interval half-width. Reward MSE and correlation use the noise-free normalized test reward at each held-out logged test action.

| Regime | Method | Paper reward MSE | Reproduced reward MSE | Paper reward correlation | Reproduced reward correlation | Paper runtime (s) | Reproduced runtime (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| 200, shift −1.0 | GenPQR | 0.91 ± 0.11 | **0.893 ± 0.107** | 0.66 ± 0.03 | **0.666 ± 0.027** | 5.22 ± 0.08 | **5.95 ± 0.11** |
| 200, shift −1.0 | DeepPQR | 2.60 ± 0.15 | **2.441 ± 0.129** | 0.46 ± 0.03 | **0.468 ± 0.023** | 7.33 ± 0.10 | **9.05 ± 0.13** |
| 1,000, shift −1.0 | GenPQR | 0.76 ± 0.08 | **0.781 ± 0.084** | 0.73 ± 0.02 | **0.725 ± 0.026** | 27.76 ± 0.42 | **29.22 ± 0.30** |
| 1,000, shift −1.0 | DeepPQR | 1.48 ± 0.10 | **1.390 ± 0.088** | 0.61 ± 0.03 | **0.616 ± 0.031** | 38.84 ± 0.60 | **44.07 ± 0.40** |
| 2,500, shift 0.0 | GenPQR | 0.60 ± 0.06 | **0.578 ± 0.056** | 0.73 ± 0.02 | **0.742 ± 0.023** | 64.09 ± 0.90 | **73.28 ± 0.70** |
| 2,500, shift 0.0 | DeepPQR | 0.70 ± 0.07 | **0.677 ± 0.068** | 0.73 ± 0.02 | **0.746 ± 0.021** | 92.82 ± 1.28 | **113.77 ± 1.05** |

Intervals use mean ± 1.96 × sample standard deviation / sqrt(100). The rare-anchor MSE intervals do not overlap. At 200 trajectories, GenPQR is lower in 99 of 100 paired seeds. At 1,000, it is lower in 95 of 100. The ratio of the two method means is 2.732 at 200 trajectories and 1.779 at 1,000. At 2,500 common-anchor trajectories, GenPQR is lower in 63 of 100 pairs, with a 1.172 DeepPQR/GenPQR mean ratio. The common-anchor MSE intervals overlap.

The realized anchor frequency averaged 15.57% at 200 trajectories and 15.59% at 1,000. Mean anchor counts were 311.5 of 2,000 transitions and 1,558.95 of 10,000 transitions. In the 2,500/common setting the frequency was 25.12%, with 6,279.26 of 25,000 transitions on average. These empirical frequencies match the Figure 1 rows.

## Protocol and estimator audit

The experiment uses the authors' synthetic simulator and matched estimators from pinned commit b1cc294487a95f3a588add1e3524ee690c7100e5. The three trajectory/shift pairs are (200, −1), (1,000, −1), and (2,500, 0), with 300 held-out test trajectories per seed and seeds 0–99. State dimension is five, action count is five, trajectory horizon is 10, discount is 0.9, planner alpha is one, and action zero has a known zero reward. The simulator generates test rollouts from the same seed-specific MDP parameters under a separate rollout seed offset by 10,000.

Both methods receive the same fitted AIRL behavior policy for each pair. AIRL uses the author's (64, 64) networks, learning rate 0.001, 60 behavior-cloning warm-start epochs and 80 adversarial updates. Policy probabilities are clipped to [0.01, 0.99] and renormalized. GenPQR uses the authors' neural (128, 128) dueling FQE with learning rate 0.005, 8 Bellman iterations and 4 regression epochs per iteration. DeepPQR uses its separate author-provided anchor-Q and final reward-regression networks, retaining 80 anchor iterations, 3 epochs per iteration and 200 final regression epochs. Thus its anchor-only downstream fit is correctly distinct from GenPQR's all-action FQE, while the policy estimate is shared.

The training data passed to fitting contains states, actions, next states, done flags, known normalization values and simulator transition parameters. The local runner drops training rewards and true training reward matrices before fitting. The DeepPQR implementation itself explicitly discards its optional rewards argument. Test reward truth is only read after both method predictions are made. The MSE therefore uses held-out truth for evaluation, not fitting or selection.

The author code leaves AIRL's global PyTorch initialization state dependent on process history. For deterministic, restartable paired seeds, this reproduction explicitly initializes Torch with the replicate index before AIRL. The same policy object is then used for both methods. That RNG convention is the material estimation-protocol deviation and is recorded in the per-run manifest. It provides a reproducible interpretation of the intended seed-level protocol.

The pinned simulator resets a state that exits the bounded region to zero. Appendix C's prose describes uniform resetting within the region. The reproduction uses the pinned implementation as requested and records this paper-text/code discrepancy. The evaluation follows the author runner and scores logged test actions against the noise-free reward matrix, instead of averaging an error over all actions.

## Compute and runtime

The hardware was an Intel i5-13400F and an RTX 4060 with 8 GiB VRAM. The author implementation constructs CPU networks and tensors, so estimator fitting used four CPU workers under WSL2; the RTX 4060 was not used for training. Python was 3.10.14, PyTorch was 2.11.0+cpu, and the remaining dependencies followed the author's pinned requirements. Total experiment wall time was 72:03.3. The largest recorded worker RSS was 371.4 MiB. WSL had roughly 6.3 GiB available during the run. Personal compute-service spending was zero.

Per-method runtime follows the author runner's convention of crediting the shared AIRL fit to each method. The reproduced times are higher than the Figure 1 timings, with differences from approximately 5% to 23% by row. Paper hardware and its exact software execution conditions are not established in the inspected paper passage, so runtime agreement is not a reproduction acceptance criterion.

## Deviations, interruptions, and failures

- The measured run uses the requested CPU and no paid cloud compute.
- The author test requirements omit scikit-learn even though one test imports LightGBM's sklearn interface. The initial test invocation produced five passes and one missing-dependency failure. Installing scikit-learn 1.7.2 resolved it and the full suite passed, six of six.
- An initial full-run launch through the Windows shell substituted only seed 0. Its three completed pairs were preserved and reused as valid seed-0 checkpoints. The subsequent WSL launcher explicitly expanded seeds 0–99 and confirmed 297 remaining pairs. The final run log records 300 complete seed pairs and zero estimator failures.
- The validation runner matched the author's Experiment 1 entry point exactly on the 200-trajectory seed-0 pilot after setting identical Torch initialization: both methods' MSE, correlation and anchor counts agreed exactly.
- The repository had no root-level or reproduction-folder license file at the pinned commit. The source was fetched for this local reproduction; this report does not assert broader reuse rights.

## Files and reproducibility

- Paired per-seed metrics for all 600 method results: [results/per_seed_results.csv](results/per_seed_results.csv)
- Aggregate metrics, intervals, counts and source manifest: [results/summary.csv](results/summary.csv) and [results/summary.json](results/summary.json)
- Atomic per-pair checkpoints and the reproducibility manifest: [results/full](results/full)
- Complete run stdout and progress: [logs/full-20261201.log](logs/full-20261201.log)
- GPU telemetry sampled during the CPU run: [logs/full-gpu.csv](logs/full-gpu.csv)
- Author tests and validation: [logs/author-tests-20261201-final.log](logs/author-tests-20261201-final.log)
- Dependency version lock: [logs/cpu-freeze.txt](logs/cpu-freeze.txt)
- Checkpointed reproduction runner: [run_experiment1.py](run_experiment1.py)
- Results validator and summary generator: [summarize_results.py](summarize_results.py)
- Experiment plan, compute budget, and audit log: [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md), [COMPUTE_BUDGET.md](COMPUTE_BUDGET.md), and [RESEARCH_LOG.md](RESEARCH_LOG.md)
- Agent activity trace: [AGENT_TRACE.md](AGENT_TRACE.md)

The author paper and code are [paper v3](https://arxiv.org/html/2509.21172v3) and the [pinned Experiment 1 source](https://github.com/Larsvanderlaan/rl-eval-kit/tree/b1cc294487a95f3a588add1e3524ee690c7100e5/submissions/irl/experiments/conference_genpqr/repro).
