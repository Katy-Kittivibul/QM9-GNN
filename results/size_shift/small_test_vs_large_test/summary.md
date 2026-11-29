# Size shift: S0 on `small_test` and `large_test`

`small_test`: 3226 molecules like the training data (at most 8 heavy atoms). `large_test`: 12000 molecules. Conformal multipliers fitted on `small_cal` only. One model, so there is no spread over seeds. Molecules whose input charges do not sum to zero (known data issue): 15.8% and 19.8%.

## Accuracy

| property | MAE small | MAE large | large / small | bias / MAE, large | baseline MAE, large | S0 / baseline, large | correlation, large |
|---|---|---|---|---|---|---|---|
| dipole (D) | 0.3357 | 0.4626 | 1.4 | -0.03 | 1.158 | 0.40 | 0.894 |
| polar (a0^3) | 0.1912 | 6.692 | 35.0 | -1.00 | 11.2 | 0.60 | 0.992 |
| homo (eV) | 0.07399 | 0.1157 | 1.6 | -0.56 | 0.4383 | 0.26 | 0.967 |
| lumo (eV) | 0.0725 | 0.1322 | 1.8 | +0.64 | 1.029 | 0.13 | 0.991 |
| gap (eV) | 0.09934 | 0.1897 | 1.9 | +0.76 | 1.074 | 0.18 | 0.985 |
| r2 (a0^2) | 2.093 | 119.9 | 57.3 | -1.00 | 294.1 | 0.41 | 0.998 |
| zpve (eV) | 0.006881 | 0.3082 | 44.8 | -1.00 | 0.8245 | 0.37 | 0.999 |
| u0 (eV) | 0.02549 | 0.1679 | 6.6 | +0.86 | 0.876 | 0.19 | 1.000 |
| u298 (eV) | 0.02581 | 0.1735 | 6.7 | +0.86 | 0.875 | 0.20 | 1.000 |
| h298 (eV) | 0.0257 | 0.1717 | 6.7 | +0.86 | 0.8755 | 0.20 | 1.000 |
| g298 (eV) | 0.02557 | 0.1036 | 4.1 | +0.65 | 0.8725 | 0.12 | 1.000 |
| cv (cal/(mol K)) | 0.08006 | 2.303 | 28.8 | -1.00 | 4.732 | 0.49 | 0.994 |

Bias is the mean of prediction minus target; +1 or -1 means every error has the same sign. The baseline predicts the training mean (plus the per-element reference for the four energies). Correlation is between predictions and targets (Pearson).

## Does the predicted uncertainty grow with the error?

| property | MAE, large / small | median sigma, large / small | sigma AUROC, large vs small | NLL small | NLL large |
|---|---|---|---|---|---|
| dipole | 1.4 | 1.2 | 0.53 | 0.20 | 1.52 |
| polar | 35.0 | 1.3 | 0.68 | -1.94 | 866.22 |
| homo | 1.6 | 1.1 | 0.55 | -0.17 | 1.56 |
| lumo | 1.8 | 1.1 | 0.55 | -0.75 | 2.45 |
| gap | 1.9 | 1.1 | 0.55 | -0.61 | 3.08 |
| r2 | 57.3 | 1.1 | 0.58 | -2.90 | 2360.41 |
| zpve | 44.8 | 1.0 | 0.49 | -2.70 | 1938.17 |
| u0 | 6.6 | 1.2 | 0.65 | 2.12 | 119.35 |
| u298 | 6.7 | 1.2 | 0.66 | 1.74 | 117.03 |
| h298 | 6.7 | 1.2 | 0.65 | 2.51 | 119.19 |
| g298 | 4.1 | 1.3 | 0.71 | 0.06 | 30.76 |
| cv | 28.8 | 1.0 | 0.48 | -2.09 | 801.23 |
| **mean** |  |  | 0.59 | -0.38 | 530.08 |

AUROC: chance that a large molecule gets a larger sigma than a small one (0.5: no difference). For the sum readouts (polar, zpve, u0, u298, h298, g298, cv) sigma grows with the atom count by construction.

## Coverage (%), averaged over the 12 properties

| nominal | small, gaussian | small, conformal | large, gaussian | large, conformal |
|---|---|---|---|---|
| 50% | 34.7 | 48.9 | 9.0 | 11.9 |
| 80% | 59.3 | 79.5 | 16.2 | 22.3 |
| 90% | 70.2 | 89.8 | 20.0 | 28.1 |
| 95% | 77.6 | 94.8 | 23.0 | 33.0 |

## Coverage (%) at nominal 90%

| property | small, gaussian | small, conformal | large, gaussian | large, conformal |
|---|---|---|---|---|
| dipole | 80.6 | 89.2 | 63.2 | 73.3 |
| polar | 76.7 | 89.8 | 0.1 | 0.1 |
| homo | 77.7 | 90.6 | 58.5 | 74.2 |
| lumo | 75.1 | 90.3 | 47.1 | 64.4 |
| gap | 74.4 | 90.3 | 44.8 | 64.6 |
| r2 | 74.0 | 91.0 | 0.0 | 0.0 |
| zpve | 76.5 | 90.3 | 0.0 | 0.0 |
| u0 | 55.3 | 89.0 | 3.3 | 8.3 |
| u298 | 56.1 | 88.9 | 3.1 | 8.0 |
| h298 | 56.3 | 89.1 | 3.4 | 8.3 |
| g298 | 61.6 | 88.6 | 16.5 | 35.9 |
| cv | 78.4 | 91.1 | 0.0 | 0.0 |

## Does the uncertainty rank the errors?

| property | Spearman small | Spearman large | MAE left, small | MAE left, large | MAE left, oracle large |
|---|---|---|---|---|---|
| dipole | 0.647 | 0.508 | 0.41 | 0.60 | 0.30 |
| polar | 0.391 | 0.065 | 0.61 | 0.99 | 0.92 |
| homo | 0.427 | 0.269 | 0.66 | 0.80 | 0.36 |
| lumo | 0.426 | 0.197 | 0.66 | 0.83 | 0.38 |
| gap | 0.405 | 0.236 | 0.67 | 0.80 | 0.38 |
| r2 | 0.263 | 0.803 | 0.72 | 0.83 | 0.80 |
| zpve | 0.277 | -0.262 | 0.68 | 1.03 | 0.91 |
| u0 | 0.453 | 0.325 | 0.49 | 0.81 | 0.57 |
| u298 | 0.444 | 0.330 | 0.49 | 0.81 | 0.58 |
| h298 | 0.439 | 0.320 | 0.50 | 0.81 | 0.57 |
| g298 | 0.420 | 0.382 | 0.50 | 0.64 | 0.34 |
| cv | 0.331 | -0.140 | 0.69 | 1.02 | 0.86 |
| **mean** | 0.410 | 0.253 | 0.59 | 0.83 | 0.58 |

"MAE left" is the error after removing the 50% of molecules with the largest sigma, relative to the error on the whole set.

## Gate weights, small -> large

| property | covalent | conjugation | noncovalent | geometry |
|---|---|---|---|---|
| dipole | 0.06 -> 0.06 | 0.21 -> 0.23 | 0.66 -> 0.64 | 0.07 -> 0.07 |
| polar | 0.08 -> 0.07 | 0.19 -> 0.21 | 0.65 -> 0.63 | 0.08 -> 0.08 |
| homo | 0.10 -> 0.09 | 0.23 -> 0.25 | 0.58 -> 0.55 | 0.10 -> 0.10 |
| lumo | 0.09 -> 0.09 | 0.24 -> 0.27 | 0.56 -> 0.54 | 0.10 -> 0.11 |
| gap | 0.09 -> 0.09 | 0.24 -> 0.26 | 0.57 -> 0.54 | 0.10 -> 0.10 |
| r2 | 0.02 -> 0.03 | 0.06 -> 0.07 | 0.89 -> 0.88 | 0.03 -> 0.03 |
| zpve | 0.09 -> 0.09 | 0.23 -> 0.25 | 0.60 -> 0.57 | 0.08 -> 0.09 |
| u0 | 0.09 -> 0.08 | 0.26 -> 0.28 | 0.57 -> 0.55 | 0.09 -> 0.09 |
| u298 | 0.09 -> 0.08 | 0.26 -> 0.28 | 0.56 -> 0.54 | 0.09 -> 0.09 |
| h298 | 0.09 -> 0.08 | 0.26 -> 0.28 | 0.57 -> 0.55 | 0.09 -> 0.09 |
| g298 | 0.09 -> 0.08 | 0.26 -> 0.28 | 0.56 -> 0.54 | 0.09 -> 0.09 |
| cv | 0.08 -> 0.08 | 0.19 -> 0.22 | 0.63 -> 0.60 | 0.09 -> 0.10 |

## Occlusion: mean |change of prediction| (training standard deviations), small -> large

| property | covalent | conjugation | noncovalent | geometry |
|---|---|---|---|---|
| dipole | 0.53 -> 0.50 | 0.32 -> 0.35 | 0.75 -> 0.79 | 0.71 -> 0.68 |
| polar | 0.15 -> 0.17 | 0.24 -> 0.34 | 0.43 -> 0.41 | 0.05 -> 0.06 |
| homo | 0.37 -> 0.35 | 0.43 -> 0.50 | 0.39 -> 0.31 | 0.44 -> 0.50 |
| lumo | 0.36 -> 0.34 | 0.25 -> 0.27 | 0.23 -> 0.21 | 0.19 -> 0.21 |
| gap | 0.38 -> 0.38 | 0.30 -> 0.34 | 0.26 -> 0.22 | 0.18 -> 0.17 |
| r2 | 0.02 -> 0.02 | 0.02 -> 0.03 | 0.76 -> 0.68 | 0.01 -> 0.01 |
| zpve | 0.16 -> 0.19 | 0.20 -> 0.28 | 0.52 -> 0.74 | 0.05 -> 0.05 |
| u0 | 0.27 -> 0.28 | 0.64 -> 0.75 | 0.61 -> 0.79 | 0.09 -> 0.10 |
| u298 | 0.28 -> 0.28 | 0.62 -> 0.73 | 0.68 -> 0.87 | 0.09 -> 0.10 |
| h298 | 0.27 -> 0.27 | 0.62 -> 0.72 | 0.65 -> 0.84 | 0.09 -> 0.10 |
| g298 | 0.27 -> 0.28 | 0.62 -> 0.73 | 0.69 -> 0.87 | 0.08 -> 0.09 |
| cv | 0.06 -> 0.07 | 0.14 -> 0.22 | 0.66 -> 0.97 | 0.07 -> 0.08 |

## Stream rankings

| property | gate: small vs large | occlusion: small vs large | gate vs occlusion, small | gate vs occlusion, large |
|---|---|---|---|---|
| dipole | 1.0 | 1.0 | 0.4 | 0.4 |
| polar | 1.0 | 1.0 | 0.8 | 0.8 |
| homo | 1.0 | 0.6 | 0.2 | -0.2 |
| lumo | 1.0 | 0.8 | -0.4 | -0.8 |
| gap | 1.0 | 1.0 | -0.4 | -0.4 |
| r2 | 1.0 | 1.0 | 0.8 | 0.8 |
| zpve | 1.0 | 1.0 | 1.0 | 1.0 |
| u0 | 1.0 | 0.8 | 0.6 | 0.8 |
| u298 | 1.0 | 1.0 | 0.8 | 0.8 |
| h298 | 1.0 | 1.0 | 0.8 | 0.8 |
| g298 | 1.0 | 1.0 | 0.8 | 0.8 |
| cv | 1.0 | 1.0 | 1.0 | 1.0 |
| **mean** | 1.00 | 0.93 | 0.53 | 0.48 |

Rank correlations over four streams, so each value is coarse.
