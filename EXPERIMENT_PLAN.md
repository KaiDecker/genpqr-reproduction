# GenPQR Experiment 1 reproduction plan

## Scope

The official challenge supplied by the user governs the verdict. The smallest complete test runs the matched comparison in Figure 1 only. The two rare-anchor settings determine the verdict and the common-anchor setting completes the specified comparison.

| Training trajectories | Anchor-logit shift | Test trajectories | Paired seeds |
|---:|---:|---:|---:|
| 200 | −1.0 | 300 | 0–99 |
| 1,000 | −1.0 | 300 | 0–99 |
| 2,500 | 0.0 | 300 | 0–99 |

Use the author implementation at commit `b1cc294487a95f3a588add1e3524ee690c7100e5` for the simulator, AIRL, Q estimation, reward reconstruction and evaluation. Pin Python and top-level dependencies. Train on states, actions, next states, done flags and the known zero normalizer. AIRL also receives the simulator's deterministic transition model as in the author runner. Both methods receive the same fitted AIRL object. Compute predictions on held-out states and logged actions. Only the evaluator receives the held-out truth. Check test generation uses the same MDP draw and a separate rollout seed with offset 10,000. Seed PyTorch with the replicate index before each matched run to make AIRL initialization reproducible across restarts and worker counts. Record this departure from the author runner.

## Decision rule

For each method and setting, report seed-level reward MSE, Pearson reward correlation, runtime in seconds and realized anchor frequency. Report mean ± `1.96 × sample SD / sqrt(n)`, with one observation per seed. The primary MSE uses noise-free normalized rewards at held-out logged actions, matching the fixed author evaluator. The author runtime credits the shared AIRL time to each method. Record actual paired wall time separately.

Use the prespecified rare-anchor criteria. Both rare-anchor GenPQR MSE intervals must lie entirely below the corresponding DeepPQR intervals and the 200-trajectory mean DeepPQR/GenPQR ratio must be at least 1.5. The prompt's falsification rule applies when either rare-anchor interval overlaps, the observed ranking reverses, or the low-sample ratio falls below 1.5. Judge the full directional claim separately from agreement with the paper's exact point estimates. A reduced run supplies provisional, scale-limited evidence. The common-anchor outcome and reward correlation are descriptive.

## Execution

Record the compute estimate before any experiment. Time one unmodified-budget paired seed per setting for data generation, AIRL, GenPQR FQE, DeepPQR fitting and whole-pair time. Measure host memory and GPU memory usage. Choose local concurrency with resource and timing measurements only. Retain logs and record failed attempts. Use atomic per-pair checkpoints and verify their provenance before resuming. Complete all 300 pairs and independently check the 600 output rows, paired counts, summary statistics, interval bounds and the verdict before writing the English report.

Sources [Paper v3](https://arxiv.org/html/2509.21172v3) · [Pinned author reproduction code](https://github.com/Larsvanderlaan/rl-eval-kit/tree/b1cc294487a95f3a588add1e3524ee690c7100e5/submissions/irl/experiments/conference_genpqr/repro) · [Official prompt](docs/OFFICIAL_PROMPT.md)
