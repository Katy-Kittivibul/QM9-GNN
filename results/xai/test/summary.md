# Explanations on `test`

500 molecules, 5 members (E0-E4 when five); ± is the sample standard deviation over members. Changes of predictions are in standard deviations of the training target.

## Gate weights (mean over atoms, then molecules)

| property | covalent | conjugation | noncovalent | geometry |
|---|---|---|---|---|
| dipole | 0.06 ± 0.03 | 0.22 ± 0.19 | 0.31 ± 0.13 | 0.40 ± 0.17 |
| polar | 0.10 ± 0.02 | 0.25 ± 0.18 | 0.38 ± 0.16 | 0.28 ± 0.16 |
| homo | 0.11 ± 0.02 | 0.27 ± 0.17 | 0.29 ± 0.12 | 0.34 ± 0.15 |
| lumo | 0.11 ± 0.03 | 0.28 ± 0.16 | 0.29 ± 0.12 | 0.32 ± 0.15 |
| gap | 0.11 ± 0.02 | 0.28 ± 0.16 | 0.29 ± 0.12 | 0.32 ± 0.15 |
| r2 | 0.03 ± 0.01 | 0.18 ± 0.22 | 0.61 ± 0.24 | 0.18 ± 0.18 |
| zpve | 0.11 ± 0.04 | 0.29 ± 0.20 | 0.36 ± 0.12 | 0.24 ± 0.15 |
| u0 | 0.11 ± 0.02 | 0.25 ± 0.16 | 0.29 ± 0.12 | 0.36 ± 0.16 |
| u298 | 0.11 ± 0.02 | 0.25 ± 0.16 | 0.29 ± 0.12 | 0.36 ± 0.16 |
| h298 | 0.11 ± 0.02 | 0.25 ± 0.16 | 0.29 ± 0.12 | 0.36 ± 0.16 |
| g298 | 0.11 ± 0.02 | 0.25 ± 0.16 | 0.29 ± 0.12 | 0.36 ± 0.16 |
| cv | 0.11 ± 0.02 | 0.26 ± 0.18 | 0.35 ± 0.13 | 0.28 ± 0.13 |

## Occlusion: mean |change of prediction| without the stream

| property | covalent | conjugation | noncovalent | geometry |
|---|---|---|---|---|
| dipole | 0.33 ± 0.21 | 0.26 ± 0.26 | 1.12 ± 0.71 | 0.63 ± 0.33 |
| polar | 0.31 ± 0.04 | 0.47 ± 0.66 | 0.82 ± 0.36 | 1.25 ± 2.59 |
| homo | 0.52 ± 0.14 | 0.28 ± 0.07 | 0.38 ± 0.10 | 0.54 ± 0.29 |
| lumo | 0.37 ± 0.08 | 0.25 ± 0.08 | 0.22 ± 0.05 | 0.51 ± 0.36 |
| gap | 0.42 ± 0.08 | 0.31 ± 0.09 | 0.31 ± 0.12 | 0.65 ± 0.45 |
| r2 | 0.01 ± 0.00 | 0.03 ± 0.05 | 0.69 ± 0.04 | 0.07 ± 0.09 |
| zpve | 0.20 ± 0.09 | 1.14 ± 1.64 | 0.61 ± 0.35 | 0.87 ± 1.61 |
| u0 | 0.31 ± 0.03 | 0.38 ± 0.46 | 0.31 ± 0.18 | 0.37 ± 0.14 |
| u298 | 0.31 ± 0.02 | 0.40 ± 0.51 | 0.29 ± 0.18 | 0.36 ± 0.14 |
| h298 | 0.31 ± 0.02 | 0.39 ± 0.49 | 0.36 ± 0.23 | 0.39 ± 0.16 |
| g298 | 0.32 ± 0.03 | 0.39 ± 0.47 | 0.26 ± 0.21 | 0.39 ± 0.18 |
| cv | 0.12 ± 0.03 | 0.62 ± 0.64 | 1.13 ± 0.68 | 0.68 ± 1.11 |

## Occlusion: error without the stream, as a multiple of the full error

| property | full MAE | covalent | conjugation | noncovalent | geometry |
|---|---|---|---|---|---|
| dipole (D) | 0.1438 | 3.7 | 3.1 | 11.9 | 6.7 |
| polar (a0^3) | 0.1753 | 14.5 | 21.0 | 39.0 | 59.1 |
| homo (eV) | 0.06291 | 5.2 | 2.8 | 3.8 | 5.2 |
| lumo (eV) | 0.05991 | 8.1 | 5.3 | 4.8 | 11.0 |
| gap (eV) | 0.08369 | 6.6 | 4.8 | 4.9 | 10.2 |
| r2 (a0^2) | 1.546 | 2.2 | 6.3 | 125.1 | 11.9 |
| zpve (eV) | 0.003904 | 45.5 | 273.9 | 139.2 | 197.7 |
| u0 (eV) | 0.01777 | 19.1 | 23.3 | 18.6 | 22.3 |
| u298 (eV) | 0.01824 | 18.3 | 23.6 | 17.1 | 21.3 |
| h298 (eV) | 0.0182 | 18.5 | 23.5 | 21.0 | 23.0 |
| g298 (eV) | 0.01794 | 19.2 | 23.4 | 15.9 | 23.5 |
| cv (cal/(mol K)) | 0.0623 | 7.9 | 41.0 | 75.5 | 41.9 |

## Do the gate and occlusion rank the streams alike?

| property | rank corr., set averages | members with same top stream | rank corr., per molecule | same top stream, per molecule |
|---|---|---|---|---|
| dipole | 0.40 ± 0.40 | 1/5 | 0.36 ± 0.31 | 33% |
| polar | 0.48 ± 0.64 | 4/5 | 0.50 ± 0.40 | 78% |
| homo | -0.28 ± 0.66 | 1/5 | 0.02 ± 0.22 | 30% |
| lumo | -0.24 ± 0.26 | 0/5 | 0.06 ± 0.16 | 16% |
| gap | 0.24 ± 0.36 | 1/5 | 0.10 ± 0.17 | 23% |
| r2 | 0.72 ± 0.23 | 3/5 | 0.72 ± 0.13 | 66% |
| zpve | 0.80 ± 0.00 | 5/5 | 0.72 ± 0.13 | 90% |
| u0 | 0.56 ± 0.33 | 5/5 | 0.40 ± 0.19 | 59% |
| u298 | 0.56 ± 0.33 | 5/5 | 0.39 ± 0.19 | 57% |
| h298 | 0.64 ± 0.33 | 5/5 | 0.45 ± 0.18 | 61% |
| g298 | 0.56 ± 0.33 | 5/5 | 0.38 ± 0.24 | 59% |
| cv | 0.84 ± 0.26 | 5/5 | 0.75 ± 0.14 | 90% |
| **mean** | 0.44 | 3.3/5 | 0.40 | 55% |

By chance: correlation 0, same top stream 25%.

## Stability across members (rank correlation between pairs)

| property | gate, streams | occlusion, streams | IG, all atoms | IG, heavy atoms only |
|---|---|---|---|---|
| dipole | 0.40 ± 0.34 | 0.66 ± 0.28 | 0.26 ± 0.09 | 0.20 ± 0.22 |
| polar | 0.20 ± 0.50 | 0.24 ± 0.57 | 0.52 ± 0.08 | 0.62 ± 0.05 |
| homo | 0.40 ± 0.34 | 0.72 ± 0.19 | 0.40 ± 0.04 | 0.45 ± 0.05 |
| lumo | 0.36 ± 0.32 | 0.40 ± 0.45 | 0.45 ± 0.04 | 0.45 ± 0.08 |
| gap | 0.36 ± 0.32 | -0.00 ± 0.59 | 0.42 ± 0.02 | 0.41 ± 0.04 |
| r2 | 0.50 ± 0.33 | 0.64 ± 0.26 | 0.67 ± 0.08 | 0.42 ± 0.19 |
| zpve | 0.44 ± 0.34 | 0.04 ± 0.64 | 0.64 ± 0.12 | 0.59 ± 0.13 |
| u0 | 0.40 ± 0.34 | 0.00 ± 0.63 | 0.51 ± 0.08 | 0.55 ± 0.14 |
| u298 | 0.40 ± 0.34 | 0.00 ± 0.63 | 0.52 ± 0.09 | 0.55 ± 0.15 |
| h298 | 0.40 ± 0.34 | 0.00 ± 0.63 | 0.52 ± 0.08 | 0.57 ± 0.13 |
| g298 | 0.40 ± 0.34 | -0.04 ± 0.64 | 0.52 ± 0.08 | 0.56 ± 0.14 |
| cv | 0.20 ± 0.50 | 0.10 ± 0.61 | 0.64 ± 0.19 | 0.52 ± 0.17 |
| **mean** | 0.37 | 0.23 | 0.51 | 0.49 |

## Faithfulness: change when atoms lose their node features

| atoms removed | attribution (mean of 12) | random (mean of 12) | heavy first (mean of 12) |
|---|---|---|---|
| 10% | 0.683 | 0.246 | 0.346 |
| 20% | 0.891 | 0.385 | 0.570 |
| 30% | 1.021 | 0.492 | 0.771 |
| 50% | 1.168 | 0.702 | 1.158 |

At 20% removed:

| property | attribution | random | heavy first | attribution / random | attribution / heavy first |
|---|---|---|---|---|---|
| dipole | 1.274 | 0.584 | 0.926 | 2.18 | 1.38 |
| polar | 1.322 | 0.482 | 0.628 | 2.75 | 2.10 |
| homo | 0.997 | 0.444 | 0.640 | 2.25 | 1.56 |
| lumo | 0.753 | 0.276 | 0.409 | 2.73 | 1.84 |
| gap | 0.877 | 0.310 | 0.460 | 2.83 | 1.91 |
| r2 | 0.429 | 0.268 | 0.297 | 1.60 | 1.44 |
| zpve | 1.337 | 0.513 | 0.978 | 2.61 | 1.37 |
| u0 | 0.735 | 0.340 | 0.478 | 2.16 | 1.54 |
| u298 | 0.747 | 0.341 | 0.480 | 2.19 | 1.56 |
| h298 | 0.737 | 0.341 | 0.479 | 2.16 | 1.54 |
| g298 | 0.739 | 0.340 | 0.482 | 2.17 | 1.54 |
| cv | 0.749 | 0.387 | 0.587 | 1.94 | 1.28 |

## Sanity check: trained model against randomised weights

| randomised | IG, all atoms | IG, heavy atoms only | gate, streams | occlusion, streams |
|---|---|---|---|---|
| heads | 0.25 | 0.16 | 1.00 | 0.41 |
| heads and fusion | 0.13 | 0.03 | -0.10 | 0.05 |
| all weights | 0.12 | -0.01 | 0.11 | 0.12 |
| *reference: another trained member* | 0.51 | 0.49 | 0.37 | 0.23 |

Rank correlations, mean of 12 properties. IG of randomised models uses the first 100 molecules. A method that depends on what was learned should be well below the reference row. The gate comes before the heads, so randomising only the heads cannot change it (1.00 there is expected). Stream correlations rest on four items each.

## Integrated Gradients

Completeness (|sum - change| within 5% of the change or 0.01, all 12 properties) passed for 99.0% of molecule-member pairs (by member: 100.0%, 95.2%, 100.0%, 99.8%, 100.0%). The largest gap was 4.2 times its limit. Steps: median 256, mean 508, max 2048.

Node features with the largest share of mean |attribution|:

| property | first | second | third |
|---|---|---|---|
| dipole | mmff_charge 20% | valence 8% | degree 8% |
| polar | h_acceptor 12% | mmff_charge 9% | element_O 9% |
| homo | mmff_charge 19% | valence 9% | degree 8% |
| lumo | mmff_charge 14% | degree 12% | element_C 11% |
| gap | mmff_charge 15% | valence 11% | element_C 10% |
| r2 | valence 11% | degree 11% | element_C 9% |
| zpve | valence 12% | element_C 11% | degree 9% |
| u0 | mmff_charge 12% | h_acceptor 9% | degree 8% |
| u298 | mmff_charge 12% | h_acceptor 9% | degree 8% |
| h298 | mmff_charge 12% | h_acceptor 9% | degree 8% |
| g298 | mmff_charge 12% | h_acceptor 9% | degree 8% |
| cv | num_h 12% | in_ring 11% | valence 10% |
