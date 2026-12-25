# E000037 results

Test accuracy (%) on the CIFAR-10 test set, mean ± std over 10 seeds (each seed an independent training subsample).

| Arm | 1000 images | 2000 images | 5000 images |
|---|---|---|---|
| dense | 56.74 ± 0.89 | 66.14 ± 0.86 | 74.78 ± 0.72 |
| wht | 58.26 ± 0.67 | 66.08 ± 0.61 | 73.49 ± 0.42 |
| quat | 57.27 ± 0.70 | 65.61 ± 0.54 | 74.48 ± 0.43 |
| logmix | 57.13 ± 0.79 | 64.81 ± 0.35 | 74.11 ± 0.52 |
| maxplus | 49.77 ± 1.42 | 59.57 ± 1.06 | 64.82 ± 0.88 |

Structured head minus dense head, per-seed difference d (pp), mean [95% CI] (Welch, uncorrected; exploratory per size)

| Family | 1000 | 2000 | 5000 |
|---|---|---|---|
| wht | +1.52 [+0.77, +2.26] | -0.06 [-0.76, +0.65] | -1.29 [-1.85, -0.72] |
| quat | +0.52 [-0.23, +1.28] | -0.53 [-1.22, +0.15] | -0.29 [-0.86, +0.27] |
| logmix | +0.38 [-0.41, +1.18] | -1.33 [-1.97, -0.69] | -0.66 [-1.26, -0.07] |
| maxplus | -6.97 [-8.10, -5.84] | -6.57 [-7.48, -5.66] | -9.96 [-10.72, -9.20] |

Interaction I = d(1000) − d(5000) (pp; > 0: structured head loses less with few data). Confirmatory: wht, quat (Holm over 2, TOST ±1.0 pp).

| Family | I (pp) | 95% CI | p (raw) | p (Holm) | p (TOST) | verdict |
|---|---|---|---|---|---|---|
| wht | +2.81 | [+2.18, +3.43] | 0.0000 | 0.0000 | 1.0000 | difference |
| quat | +0.82 | [+0.36, +1.27] | 0.0017 | 0.0017 | 0.2033 | inconclusive |
| logmix (exploratory) | +1.05 | [+0.37, +1.72] | 0.0046 | - | 0.5574 | - |
| maxplus (exploratory) | +2.99 | [+1.72, +4.25] | 0.0001 | - | 0.9980 | - |

Tuning: best validation accuracy / median over 12 trials (diverged trials)

| Arm | 1000 | 2000 | 5000 |
|---|---|---|---|
| dense | 57.6 / 56.0 (0) | 66.6 / 64.2 (0) | 75.9 / 74.1 (0) |
| wht | 58.3 / 57.4 (0) | 66.8 / 65.4 (0) | 73.9 / 72.5 (0) |
| quat | 57.6 / 56.6 (0) | 66.9 / 65.6 (0) | 74.6 / 73.3 (0) |
| logmix | 56.7 / 54.8 (0) | 65.5 / 64.3 (0) | 74.5 / 73.1 (0) |
| maxplus | 49.4 / 36.4 (0) | 61.3 / 51.2 (0) | 67.1 / 47.6 (0) |
