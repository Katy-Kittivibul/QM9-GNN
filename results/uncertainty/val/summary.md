# Accuracy and uncertainty on `val`

7738 molecules; conformal multipliers fitted on `cal` (3869 molecules). "single" is the average over E0-E4, with the sample standard deviation over seeds after ±. G0 (equal gate) is one run: indicative only.

## Mean absolute error

| property | single | ensemble | G0 | ensemble vs single | G0 vs single |
|---|---|---|---|---|---|
| dipole (D) | 0.1561 ± 0.0084 | 0.1209 | 0.1804 | -23% | +16% |
| polar (a0^3) | 0.1905 ± 0.0093 | 0.1581 | 0.181 | -17% | -5% |
| homo (eV) | 0.06474 ± 0.0018 | 0.05651 | 0.06798 | -13% | +5% |
| lumo (eV) | 0.06107 ± 0.0015 | 0.05185 | 0.06518 | -15% | +7% |
| gap (eV) | 0.08751 ± 0.0023 | 0.07587 | 0.09 | -13% | +3% |
| r2 (a0^2) | 1.576 ± 0.11 | 0.9101 | 2.33 | -42% | +48% |
| zpve (eV) | 0.004312 ± 0.00019 | 0.003022 | 0.003993 | -30% | -7% |
| u0 (eV) | 0.02061 ± 0.00085 | 0.01639 | 0.02017 | -20% | -2% |
| u298 (eV) | 0.02096 ± 0.00076 | 0.0167 | 0.0205 | -20% | -2% |
| h298 (eV) | 0.0208 ± 0.00064 | 0.01658 | 0.02047 | -20% | -2% |
| g298 (eV) | 0.02098 ± 0.00072 | 0.01682 | 0.0206 | -20% | -2% |
| cv (cal/(mol K)) | 0.0669 ± 0.0041 | 0.05443 | 0.062 | -19% | -7% |

## Negative log-likelihood (standardised units, lower is better)

| property | single | ensemble | G0 |
|---|---|---|---|
| dipole | -0.659 ± 0.04 | -1.050 | -0.606 |
| polar | -2.290 ± 0.05 | -2.545 | -2.344 |
| homo | -0.553 ± 0.03 | -0.837 | -0.516 |
| lumo | -1.352 ± 0.03 | -1.674 | -1.332 |
| gap | -0.945 ± 0.03 | -1.307 | -1.004 |
| r2 | -3.534 ± 0.08 | -3.895 | -3.163 |
| zpve | -3.794 ± 0.12 | -4.107 | -3.807 |
| u0 | -1.479 ± 0.12 | -2.857 | -1.403 |
| u298 | -1.457 ± 0.19 | -2.831 | -1.565 |
| h298 | -1.527 ± 0.12 | -2.836 | -1.572 |
| g298 | -1.690 ± 0.09 | -2.794 | -1.679 |
| cv | -2.542 ± 0.03 | -2.780 | -2.624 |
| **mean** | -1.818 | -2.459 | -1.801 |

## Coverage (%), averaged over the 12 properties

| nominal | single, gaussian | single, conformal | ensemble, gaussian | ensemble, conformal | G0, gaussian | G0, conformal |
|---|---|---|---|---|---|---|
| 50% | 38.9 | 50.4 | 62.0 | 50.4 | 38.9 | 49.8 |
| 80% | 65.6 | 80.4 | 88.0 | 80.4 | 65.7 | 80.2 |
| 90% | 76.7 | 90.3 | 94.3 | 90.3 | 76.7 | 90.2 |
| 95% | 83.7 | 95.1 | 96.9 | 95.3 | 83.6 | 95.2 |

## Coverage (%) at nominal 90%

| property | single, gaussian | single, conformal | ensemble, gaussian | ensemble, conformal | G0, gaussian | G0, conformal |
|---|---|---|---|---|---|---|
| dipole | 78.4 | 90.2 | 96.5 | 90.3 | 80.8 | 90.7 |
| polar | 83.2 | 90.7 | 95.6 | 90.6 | 83.1 | 91.5 |
| homo | 80.9 | 90.1 | 92.9 | 89.7 | 81.5 | 89.5 |
| lumo | 80.1 | 90.6 | 92.8 | 90.3 | 80.8 | 90.0 |
| gap | 78.7 | 90.3 | 91.7 | 90.3 | 79.8 | 89.4 |
| r2 | 81.0 | 90.2 | 99.6 | 90.0 | 80.1 | 90.5 |
| zpve | 83.1 | 90.0 | 98.4 | 89.9 | 82.6 | 89.5 |
| u0 | 66.6 | 90.4 | 91.9 | 91.1 | 65.5 | 90.4 |
| u298 | 66.8 | 90.2 | 91.9 | 90.4 | 65.9 | 90.1 |
| h298 | 67.0 | 90.5 | 91.8 | 90.4 | 66.3 | 90.6 |
| g298 | 70.4 | 90.2 | 92.4 | 90.3 | 70.2 | 89.6 |
| cv | 84.0 | 90.3 | 95.8 | 90.7 | 83.9 | 90.6 |

## Mean width of the 90% interval

| property | single, gaussian | single, conformal | ensemble, gaussian | ensemble, conformal | ensemble conformal q (Gaussian 1.64) |
|---|---|---|---|---|---|
| dipole (D) | 0.4802 | 0.6572 | 0.6351 | 0.4828 | 1.25 |
| polar (a0^3) | 0.6467 | 0.802 | 0.7942 | 0.6466 | 1.34 |
| homo (eV) | 0.2123 | 0.2747 | 0.2517 | 0.2249 | 1.47 |
| lumo (eV) | 0.1961 | 0.2634 | 0.2378 | 0.2165 | 1.50 |
| gap (eV) | 0.2698 | 0.3691 | 0.3263 | 0.3079 | 1.55 |
| r2 (a0^2) | 5.016 | 6.372 | 7.229 | 3.675 | 0.84 |
| zpve (eV) | 0.01408 | 0.01712 | 0.01916 | 0.01215 | 1.04 |
| u0 (eV) | 0.04521 | 0.08578 | 0.06921 | 0.06611 | 1.57 |
| u298 (eV) | 0.04631 | 0.08669 | 0.0703 | 0.06661 | 1.56 |
| h298 (eV) | 0.04571 | 0.08593 | 0.06965 | 0.06554 | 1.55 |
| g298 (eV) | 0.04913 | 0.085 | 0.07198 | 0.06626 | 1.51 |
| cv (cal/(mol K)) | 0.2306 | 0.277 | 0.2849 | 0.2278 | 1.31 |

Widths compare sharpness fairly only at equal coverage, that is between the conformal columns.

## Does the uncertainty rank the errors?

| property | Spearman single | Spearman ensemble | Spearman G0 | MAE left, single | MAE left, ensemble | MAE left, oracle |
|---|---|---|---|---|---|---|
| dipole | 0.512 | 0.546 | 0.544 | 0.53 | 0.50 | 0.27 |
| polar | 0.431 | 0.455 | 0.452 | 0.52 | 0.48 | 0.25 |
| homo | 0.432 | 0.478 | 0.422 | 0.64 | 0.61 | 0.31 |
| lumo | 0.432 | 0.482 | 0.435 | 0.61 | 0.56 | 0.29 |
| gap | 0.425 | 0.462 | 0.436 | 0.64 | 0.60 | 0.31 |
| r2 | 0.316 | 0.311 | 0.332 | 0.70 | 0.68 | 0.34 |
| zpve | 0.279 | 0.250 | 0.299 | 0.65 | 0.65 | 0.30 |
| u0 | 0.468 | 0.514 | 0.463 | 0.48 | 0.43 | 0.22 |
| u298 | 0.466 | 0.508 | 0.465 | 0.48 | 0.43 | 0.22 |
| h298 | 0.468 | 0.513 | 0.461 | 0.48 | 0.43 | 0.22 |
| g298 | 0.434 | 0.464 | 0.431 | 0.50 | 0.46 | 0.24 |
| cv | 0.381 | 0.395 | 0.411 | 0.62 | 0.58 | 0.29 |
| **mean** | 0.420 | 0.448 | 0.429 | 0.57 | 0.53 | 0.27 |

"MAE left" is the error after removing the 50% of molecules with the largest predicted sigma, relative to the error on all molecules (1 means no gain). The oracle removes by true error.
