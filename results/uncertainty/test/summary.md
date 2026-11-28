# Accuracy and uncertainty on `test`

11608 molecules; conformal multipliers fitted on `cal` (3869 molecules). "single" is the average over E0-E4, with the sample standard deviation over seeds after ±. G0 (equal gate) is one run: indicative only.

## Mean absolute error

| property | single | ensemble | G0 | ensemble vs single | G0 vs single |
|---|---|---|---|---|---|
| dipole (D) | 0.1503 ± 0.0092 | 0.1152 | 0.1724 | -23% | +15% |
| polar (a0^3) | 0.1805 ± 0.0076 | 0.1502 | 0.1745 | -17% | -3% |
| homo (eV) | 0.06331 ± 0.0017 | 0.05506 | 0.06728 | -13% | +6% |
| lumo (eV) | 0.06028 ± 0.0017 | 0.05138 | 0.0638 | -15% | +6% |
| gap (eV) | 0.08486 ± 0.0026 | 0.07384 | 0.08954 | -13% | +6% |
| r2 (a0^2) | 1.545 ± 0.1 | 0.8815 | 2.258 | -43% | +46% |
| zpve (eV) | 0.004016 ± 0.0002 | 0.002722 | 0.003822 | -32% | -5% |
| u0 (eV) | 0.02004 ± 0.00083 | 0.01592 | 0.01975 | -21% | -1% |
| u298 (eV) | 0.02032 ± 0.0008 | 0.0162 | 0.01997 | -20% | -2% |
| h298 (eV) | 0.02021 ± 0.00076 | 0.01606 | 0.02 | -21% | -1% |
| g298 (eV) | 0.02042 ± 0.0008 | 0.01642 | 0.02017 | -20% | -1% |
| cv (cal/(mol K)) | 0.06382 ± 0.003 | 0.05169 | 0.05905 | -19% | -7% |

## Negative log-likelihood (standardised units, lower is better)

| property | single | ensemble | G0 |
|---|---|---|---|
| dipole | -0.691 ± 0.05 | -1.064 | -0.621 |
| polar | -2.314 ± 0.03 | -2.555 | -2.366 |
| homo | -0.570 ± 0.05 | -0.850 | -0.510 |
| lumo | -1.364 ± 0.02 | -1.668 | -1.346 |
| gap | -0.981 ± 0.03 | -1.309 | -0.958 |
| r2 | -3.550 ± 0.07 | -3.902 | -3.166 |
| zpve | -3.813 ± 0.11 | -4.114 | -3.827 |
| u0 | -1.419 ± 0.13 | -2.839 | -1.548 |
| u298 | -1.436 ± 0.19 | -2.813 | -1.656 |
| h298 | -1.479 ± 0.12 | -2.820 | -1.605 |
| g298 | -1.729 ± 0.07 | -2.771 | -1.771 |
| cv | -2.526 ± 0.03 | -2.761 | -2.618 |
| **mean** | -1.823 | -2.456 | -1.833 |

## Coverage (%), averaged over the 12 properties

| nominal | single, gaussian | single, conformal | ensemble, gaussian | ensemble, conformal | G0, gaussian | G0, conformal |
|---|---|---|---|---|---|---|
| 50% | 38.9 | 50.4 | 61.8 | 50.3 | 38.8 | 49.6 |
| 80% | 65.6 | 80.4 | 87.7 | 80.2 | 65.2 | 80.0 |
| 90% | 76.7 | 90.2 | 94.1 | 90.0 | 76.5 | 90.0 |
| 95% | 83.5 | 95.0 | 96.9 | 95.2 | 83.3 | 95.1 |

## Coverage (%) at nominal 90%

| property | single, gaussian | single, conformal | ensemble, gaussian | ensemble, conformal | G0, gaussian | G0, conformal |
|---|---|---|---|---|---|---|
| dipole | 78.3 | 90.3 | 96.2 | 89.5 | 80.9 | 90.2 |
| polar | 83.0 | 90.6 | 95.5 | 90.4 | 83.2 | 91.0 |
| homo | 81.2 | 90.2 | 92.9 | 89.6 | 81.6 | 89.9 |
| lumo | 80.1 | 90.6 | 93.2 | 90.7 | 80.9 | 90.4 |
| gap | 79.1 | 90.3 | 91.8 | 90.1 | 79.3 | 88.6 |
| r2 | 80.9 | 89.9 | 99.5 | 90.1 | 80.1 | 90.7 |
| zpve | 83.3 | 90.1 | 98.2 | 90.0 | 82.4 | 89.6 |
| u0 | 66.2 | 90.1 | 91.4 | 90.3 | 65.4 | 90.0 |
| u298 | 66.7 | 90.1 | 91.4 | 90.0 | 65.6 | 89.8 |
| h298 | 66.8 | 90.2 | 91.4 | 89.9 | 65.6 | 90.1 |
| g298 | 70.2 | 90.0 | 91.8 | 89.4 | 68.7 | 89.5 |
| cv | 83.9 | 90.1 | 95.8 | 90.6 | 84.0 | 90.8 |

## Mean width of the 90% interval

| property | single, gaussian | single, conformal | ensemble, gaussian | ensemble, conformal | ensemble conformal q (Gaussian 1.64) |
|---|---|---|---|---|---|
| dipole (D) | 0.4678 | 0.6402 | 0.6161 | 0.4683 | 1.25 |
| polar (a0^3) | 0.6171 | 0.765 | 0.7568 | 0.6162 | 1.34 |
| homo (eV) | 0.2096 | 0.2712 | 0.2478 | 0.2214 | 1.47 |
| lumo (eV) | 0.1954 | 0.2626 | 0.2363 | 0.2152 | 1.50 |
| gap (eV) | 0.2684 | 0.3672 | 0.3223 | 0.3041 | 1.55 |
| r2 (a0^2) | 4.946 | 6.282 | 7.12 | 3.619 | 0.84 |
| zpve (eV) | 0.01342 | 0.01631 | 0.01833 | 0.01162 | 1.04 |
| u0 (eV) | 0.04292 | 0.08148 | 0.06616 | 0.06319 | 1.57 |
| u298 (eV) | 0.04394 | 0.08228 | 0.06711 | 0.06358 | 1.56 |
| h298 (eV) | 0.04368 | 0.08212 | 0.06684 | 0.06289 | 1.55 |
| g298 (eV) | 0.04678 | 0.08092 | 0.0688 | 0.06334 | 1.51 |
| cv (cal/(mol K)) | 0.2223 | 0.267 | 0.2734 | 0.2186 | 1.31 |

Widths compare sharpness fairly only at equal coverage, that is between the conformal columns.

## Does the uncertainty rank the errors?

| property | Spearman single | Spearman ensemble | Spearman G0 | MAE left, single | MAE left, ensemble | MAE left, oracle |
|---|---|---|---|---|---|---|
| dipole | 0.507 | 0.524 | 0.530 | 0.55 | 0.52 | 0.27 |
| polar | 0.427 | 0.455 | 0.445 | 0.55 | 0.52 | 0.27 |
| homo | 0.427 | 0.473 | 0.417 | 0.65 | 0.60 | 0.31 |
| lumo | 0.421 | 0.463 | 0.429 | 0.63 | 0.59 | 0.31 |
| gap | 0.411 | 0.462 | 0.425 | 0.66 | 0.63 | 0.32 |
| r2 | 0.304 | 0.291 | 0.308 | 0.71 | 0.70 | 0.33 |
| zpve | 0.277 | 0.266 | 0.300 | 0.69 | 0.70 | 0.33 |
| u0 | 0.458 | 0.501 | 0.459 | 0.50 | 0.46 | 0.23 |
| u298 | 0.455 | 0.498 | 0.452 | 0.50 | 0.46 | 0.23 |
| h298 | 0.457 | 0.499 | 0.458 | 0.50 | 0.46 | 0.23 |
| g298 | 0.431 | 0.457 | 0.419 | 0.52 | 0.49 | 0.25 |
| cv | 0.375 | 0.412 | 0.381 | 0.64 | 0.61 | 0.32 |
| **mean** | 0.412 | 0.442 | 0.418 | 0.59 | 0.56 | 0.28 |

"MAE left" is the error after removing the 50% of molecules with the largest predicted sigma, relative to the error on all molecules (1 means no gain). The oracle removes by true error.
