# Compute budget

## Pre-run estimate

Recorded before fitting on 2026-11-30 (Asia/Shanghai). Use the local i5-13400F with 10 physical cores and 16 logical processors. WSL2 reports 7,868 MiB RAM and 2,048 MiB swap. The RTX 4060 reports 8,188 MiB total with 1,878 MiB occupied at the initial WSL check. The pinned author modules build CPU tensors and networks. Start with the CPU backend for the reference run. Personal incremental spending on compute services is zero.

Figure 1 reports method times of 5.22 and 7.33, 27.76 and 38.84, and 64.09 and 92.82 across the three settings. The pinned plotting code labels time in seconds. Summing those values at 100 seeds per setting gives 23,606 seconds, or 6.56 serial hours, as a conservative reference. The author bookkeeping includes shared AIRL in each method's time, while our paired wall time pays for it once and adds data generation and evaluation. Four perfectly scaling workers would take about 98 minutes using that gross reference. The figure provides no hardware basis for transferring this estimate directly. Local pilot measurements will replace the reference before the full launch.

## Pilot and full-run estimate

On 2026-12-01, seed 0 ran successfully at all three full settings on the pinned code using Python 3.10.14, CPU-only PyTorch 2.11.0, and one CPU worker. Paired wall time was 8.93 s at 200 trajectories, 44.55 s at 1,000, and 97.74 s at 2,500, or 151.22 seconds total for one three-setting seed block. A 100-seed run therefore estimates 4.20 serial hours. Four workers have a first-order estimate of 1.05 hours. A conservative 2× allowance for scheduling and Windows/WSL variation gives a 2.1-hour wall-clock budget. Peak worker RSS was 366 MiB; four workers need about 1.5 GiB for Python processes, plus the parent and system. WSL reported 7.2 GiB available before fitting and 6.9 GiB during the 1,000-trajectory profile. No GPU memory was used for model fitting. Keep four workers, which is below the 10 physical cores, and let the seed-level checkpoints support restart.

The author-reported runtime appears in seconds on the Figure 1 axis. The runtime comparison is descriptive because it depends on the author's unreported hardware and software environment.

## Measured full run

The final full run finished in 4,323.3 seconds (72 minutes 3.3 seconds), about 14% above the ideal four-worker estimate and within the planned allowance. Four worker processes peaked at 371.4 MiB RSS each. WSL memory remained available throughout. The background GPU monitor saw up to 2,182 MiB occupied VRAM, which includes normal desktop usage. Model fitting ran on CPU and PyTorch reported CUDA unavailable.
