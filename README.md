# Inverse Reinforcement Learning with Just Classification and a Few Regressions

Independent reproduction of Figure 1, Experiment 1, for the NeurIPS 2026 Reproduction Hackathon.

**Verified under the pinned implementation** in the two specified rare-anchor regimes. With 200 training trajectories, reward MSE was 0.893 ± 0.107 for GenPQR and 2.441 ± 0.129 for DeepPQR. With 1,000 trajectories, it was 0.781 ± 0.084 and 1.390 ± 0.088, respectively. The DeepPQR/GenPQR mean MSE ratios were 2.73 and 1.78. Each setting used 100 matched seeds and 300 independent test trajectories per seed. The 2,500-trajectory common-anchor result is descriptive. [Paper v3](https://arxiv.org/abs/2509.21172v3) · [English report](EXPERIMENT_REPORT.md)

## Reproduce locally

On Linux or WSL2 with Git, Bash, and [uv](https://docs.astral.sh/uv/getting-started/installation/) installed, run:

```bash
bash reproduce.sh --check
bash reproduce.sh --full
```

The check installs the locked CPU environment, verifies source and evidence hashes, recalculates the confidence intervals from the published checkpoints, and runs the six author tests. The full command fits all 300 pairs, resumes valid checkpoints on repeat invocation, and writes new results under `reproduced/`. It requires network access to fetch the fixed author commit and dependencies. Set `GENPQR_JOBS` to change the default four workers or `GENPQR_OUTPUT` to select a different output directory. The recorded full run on a local CPU took 72 minutes 3 seconds. [Compute budget](COMPUTE_BUDGET.md)

## Evidence

- [Aggregate results](results/summary.csv) and [600 per-seed method results](results/per_seed_results.csv)
- [300 paired checkpoints](results/full), [run log](logs/full-20261201.log), and [six author tests](logs/author-tests-20261201-final.log)
- [Experiment plan](EXPERIMENT_PLAN.md), [implementation and license audit](THIRD_PARTY.md), [research log](RESEARCH_LOG.md), and [agent trace](AGENT_TRACE.md)
- [Competition submission worksheet](SUBMISSION.md)
