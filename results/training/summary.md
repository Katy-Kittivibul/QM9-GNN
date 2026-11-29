# Training runs and the choices made on validation

## Training runs

| run | folder | epochs | hours | best MAE | at epoch | NLL there | lowest NLL (epoch) |
|---|---|---|---|---|---|---|---|
| E0 | main_seed0 | 100 | 1.13 | 0.0373 | 100 | -1.81 | -2.06 (71) |
| E1 | main_seed1 | 100 | 2.89 | 0.0396 | 99 | -1.79 | -2.00 (67) |
| E2 | main_seed2 | 100 | 2.88 | 0.0364 | 99 | -1.80 | -2.04 (75) |
| E3 | main_seed3 | 100 | 3.03 | 0.0374 | 100 | -1.87 | -2.06 (75) |
| E4 | main_seed4 | 100 | 3.04 | 0.0387 | 100 | -1.83 | -2.04 (75) |
| G0 | gate_equal_seed0 | 100 | 2.58 | 0.0400 | 100 | -1.80 | -1.98 (70) |
| S0 | size_seed0 | 100 | 0.85 | 0.0514 | 100 | -0.87 | -1.61 (66) |

Total 16.4 h (sum of epoch times). MAE is the mean standardised validation MAE; NLL is the mean standardised validation negative log-likelihood after the MSE warm-up.

## Validation MAE at each checkpoint

| property | E0-E4 mean ± std | G0 (equal gate) | G0 vs E mean | S0 (small_val) |
|---|---|---|---|---|
| dipole (D) | 0.1561 ± 0.0084 | 0.1804 | +16% | 0.3229 |
| polar (a0^3) | 0.1905 ± 0.0093 | 0.181 | -5% | 0.1966 |
| homo (eV) | 0.06474 ± 0.0018 | 0.06798 | +5% | 0.07105 |
| lumo (eV) | 0.06107 ± 0.0015 | 0.06518 | +7% | 0.07232 |
| gap (eV) | 0.08751 ± 0.0023 | 0.09 | +3% | 0.09783 |
| r2 (a0^2) | 1.576 ± 0.11 | 2.33 | +48% | 2.052 |
| zpve (eV) | 0.004312 ± 0.00019 | 0.003993 | -7% | 0.006783 |
| u0 (eV) | 0.02061 ± 0.00085 | 0.02017 | -2% | 0.0236 |
| u298 (eV) | 0.02096 ± 0.00076 | 0.0205 | -2% | 0.02384 |
| h298 (eV) | 0.0208 ± 0.00064 | 0.02047 | -2% | 0.02386 |
| g298 (eV) | 0.02098 ± 0.00072 | 0.0206 | -2% | 0.02401 |
| cv (cal/(mol K)) | 0.0669 ± 0.0041 | 0.062 | -7% | 0.08298 |
| mean standardised | 0.0379 ± 0.0013 | 0.03999 | +6% | 0.05144 |

S0 is not comparable with E0-E4: other molecules, less training data and another standardisation.

## Model options (short runs, standardised MAE, mean over seeds)

| variant | seeds | mean of 12 | polar | cv |
|---|---|---|---|---|
| baseline | 2 | 0.1158 | 0.0604 | 0.0430 |
| ncov_mean | 2 | 0.1259 | 0.0754 | 0.0606 |
| polar_cv_attention | 2 | 0.1168 | 0.0589 | 0.0445 |

## Training settings (short runs, standardised MAE after the last epoch)

| variant | each seed | mean |
|---|---|---|
| base | 0.1260, 0.1262 | 0.1261 |
| clip100 | 0.1241, 0.1333 | 0.1287 |
| ramp5 | 0.1223, 0.1232 | 0.1227 |
| lr1e-3 | 0.1141, 0.1156 | 0.1148 |
| batch128 | 0.1460, 0.1455 | 0.1458 |
| lr1e-3_ramp5 | 0.1103, 0.1114 | 0.1108 |
| lr2e-3_ramp5 | 0.1178, 0.1076 | 0.1127 |

Baseline: learning rate 5e-4, gradient clip 5, batch 64, no loss ramp; each other variant changes what its name says.
