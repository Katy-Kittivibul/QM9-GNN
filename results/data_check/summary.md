# Net charge of the input molecules

## Molecules whose formal charges do not sum to zero

Main train, val and test together: 13719 of 73514 (18.7%), net charge from -2 to +5.

| split | set | molecules | net charge not zero | share |
|---|---|---|---|---|
| main | train | 54168 | 10214 | 18.9% |
| main | val | 7738 | 1406 | 18.2% |
| main | cal | 3869 | 797 | 20.6% |
| main | test | 11608 | 2099 | 18.1% |
| size | small_train | 15057 | 2216 | 14.7% |
| size | small_val | 2151 | 324 | 15.1% |
| size | small_cal | 1076 | 162 | 15.1% |
| size | small_test | 3226 | 510 | 15.8% |
| size | large_test | 12000 | 2380 | 19.8% |
| size | large_finetune | 1000 | 198 | 19.8% |
| size | large_finetune_val | 500 | 78 | 15.6% |
| size | large_recal | 1000 | 178 | 17.8% |

## Test error of the main ensemble (MAE)

9509 molecules with zero net charge, 2099 with another.

| property | zero | not zero | ratio |
|---|---|---|---|
| dipole (D) | 0.1112 | 0.1334 | 1.20 |
| polar (a0^3) | 0.1382 | 0.2047 | 1.48 |
| homo (eV) | 0.05241 | 0.06704 | 1.28 |
| lumo (eV) | 0.0487 | 0.06354 | 1.30 |
| gap (eV) | 0.06983 | 0.092 | 1.32 |
| r2 (a0^2) | 0.8742 | 0.9146 | 1.05 |
| zpve (eV) | 0.002656 | 0.003024 | 1.14 |
| u0 (eV) | 0.0138 | 0.02554 | 1.85 |
| u298 (eV) | 0.01407 | 0.02585 | 1.84 |
| h298 (eV) | 0.01397 | 0.02556 | 1.83 |
| g298 (eV) | 0.01434 | 0.02582 | 1.80 |
| cv (cal/(mol K)) | 0.05064 | 0.05645 | 1.11 |
| **mean standardised** | 0.02843 | 0.03853 | 1.36 |

This is a correlation. The affected molecules may be harder for other reasons.
