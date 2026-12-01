# NeurIPS 2026 Reproduction Hackathon

**Ready for Submission.** The official form was listed as TBD when checked on 2026-12-01. Formal submission is pending. [Official Hackathon page](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/README)

| Field | Value |
|---|---|
| Paper | Inverse Reinforcement Learning with Just Classification and a Few Regressions |
| Paper version | [arXiv 2509.21172v3](https://arxiv.org/abs/2509.21172v3) |
| Target | Figure 1, Experiment 1 |
| Scientific verdict | **Verified under the pinned implementation** in the specified rare-anchor regimes |
| Author code | [Pinned commit b1cc294](https://github.com/Larsvanderlaan/rl-eval-kit/tree/b1cc294487a95f3a588add1e3524ee690c7100e5/submissions/irl/experiments/conference_genpqr/repro) |
| Scale | 3 regimes, 100 matched seeds per regime, 300 independent test trajectories per seed, 600 method results |
| GitHub | [genpqr-reproduction](https://github.com/KaiDecker/genpqr-reproduction) |
| Release | [v1.0.0](https://github.com/KaiDecker/genpqr-reproduction/releases/tag/v1.0.0) |
| Public Static Space | [genpqr-reproduction](https://huggingface.co/spaces/KaiDecker/genpqr-reproduction) |
| Agent Trace dataset | [genpqr-reproduction-agent-trace](https://huggingface.co/datasets/KaiDecker/genpqr-reproduction-agent-trace) |
| Agent | OpenAI Codex |
| Participant involvement | The participant selected the paper, supplied the official prompt and the final experimental protocol, and directed the publication scope. |
| Compute | Local CPU via WSL2, 72 minutes 3 seconds for the recorded full sweep, zero paid compute |

GenPQR's reward MSE intervals lie below DeepPQR's at both rare-anchor settings. The DeepPQR/GenPQR mean MSE ratios are 2.73 at 200 training trajectories and 1.78 at 1,000. The 2,500-trajectory common-anchor result is descriptive. The report compares MSE, Pearson correlation, runtime, and normal-approximation 95% confidence intervals with Figure 1, and documents the explicit per-replicate Torch state, boundary-reset discrepancy, and missing scikit-learn dependency. [English report](EXPERIMENT_REPORT.md)

The official form also asks for the agent model and whether the participant consulted other reproductions. Confirm these details when completing the form.
