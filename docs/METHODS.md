# Methods

What was done and why. Numbers and tables are in `results/`; changes of plan are in
[`DECISIONS.md`](DECISIONS.md).

## 1. Question

When can this model's predictions and explanations be trusted?

| # | Sub-question | Evidence |
|---|---|---|
| Q1 | Are the uncertainty estimates calibrated and useful? | Coverage, likelihood, selective prediction |
| Q2 | Are the explanations faithful and stable? | Occlusion, removal test, randomised weights, agreement across seeds |
| Q3 | What breaks on larger molecules? | The same measures on small and 9-heavy-atom molecules |

Out of scope: equivariant networks, benchmark records, leave-one-stream-out
retraining, other datasets. Transfer learning to large molecules was optional and was
not done.

## 2. Data and splits

QM9 as provided by PyTorch Geometric (energies in eV), with bond tables and geometries
from `gdb9.sdf`. 128,972 of 130,791 molecules are used; 1,819 are excluded because
their bond table gives a carbon a total bond order above four, so RDKit sanitization
fails. No repair is attempted. The **net-charge issue** in section 10 affects the rest.

The 130,791 are QM9's 133,885 entries without the 3,054 listed as uncharacterized and
40 more: the PyTorch Geometric loader receives no molecule for them because of how it
reads the file (`data/qm9.py`). They can be read otherwise, and are left out only to
keep the data the splits were made from.

| Split | Set | Molecules | Used for |
|---|---|---|---|
| main (random 3/5) | train | 54,168 | Fitting |
| | val | 7,738 | Checkpoints and settings |
| | cal | 3,869 | Conformal calibration only |
| | test | 11,608 | Final evaluation only |
| size (at most 8 heavy atoms) | small_train / val / cal / test | 15,057 / 2,151 / 1,076 / 3,226 | As above, for S0 |
| size (9 heavy atoms) | large_test | 12,000 | Shifted evaluation |
| | large_finetune, _val, large_recal | 1,000 / 500 / 1,000 | Reserved, unused |

Split seed 42. Sets within a split are disjoint, indices are committed, and a model is
never scored on the other split's sets. Target statistics, energy references and input
scaling come from the training set of the run and are stored in its checkpoint.

## 3. Inputs

### 3.1 Atoms (20 features)

Element (H, C, N, O, F), hybridisation (sp, sp2, sp3, other), aromatic, attached
hydrogens, formal charge, in ring, degree, valence, mass, MMFF94 partial charge,
electronegativity, hydrogen-bond donor and acceptor flags. Hydrogens are explicit atoms.

The QM9 Mulliken charges are not used: they come from the same quantum calculations as
the targets. MMFF94 charges depend on connectivity only.

### 3.2 Four edge streams

All edges are stored in both directions.

| Stream | Edges | Features | Meaning and limits |
|---|---|---|---|
| Covalent | Bonded pairs | Bond order, in ring, conjugated, stereo (9) | Bond graph; stereo assigned from 3D |
| Conjugation | Conjugated bonds | Bond order, in ring (5) | RDKit's graph rule; ignores planarity and hyperconjugation |
| Non-covalent | All pairs 3 or more bonds apart, no cutoff | Electrostatic, van der Waals, H-bond candidate, 1-4 flag, both elements (14), and 48 distance functions | Force-field pairs within one molecule |
| Geometry | All pairs within 5 Å | 32 distance functions, cosine cutoff on messages | Distances only: no angles or chirality |

The streams overlap on purpose. A cumulene correction removes RDKit's conjugation flag
between the two perpendicular double bonds of an allene.

Non-covalent terms follow MMFF94. Pairs one or two bonds apart are excluded; 1-4 pairs
are flagged and their electrostatic term scaled by 0.75.

- Electrostatic: 332.07 q_i q_j / (r + 0.05), in kcal/mol.
- van der Waals: buffered 14-7 energy,
  e (1.07 R / (r + 0.07 R))^7 (1.12 R^7 / (r^7 + 0.12 R^7) - 2).
- Both are compressed with sign(v) log(1 + |v|) and standardised on the training set.
- Hydrogen-bond candidate: H on N or O paired with N, O or F, without an angle check.

Distances are expanded in Gaussians on an even grid (0 to 5 Å and 0 to 13 Å). The
geometries are DFT-optimised, so the model assumes such a geometry is available.

## 4. Model

- **Streams:** each has a linear input layer and three GINEConv layers (hidden size
  128, ReLU, LayerNorm, residual connection). Messages are summed. A GINEConv message
  is ReLU(h_j + W e_ij), and the update is an MLP of (1 + eps) h_i plus the messages.
- **Fusion gate:** for each atom and property, a small network reads the four stream
  vectors and a 16-number property embedding and outputs four weights (softmax). The
  fused atom vector is the weighted sum, followed by LayerNorm. G0 fixes every weight
  at 1/4.
- **Sum readout** (polar, zpve, u0, u298, h298, g298, cv): each atom gives a
  contribution to the mean and a positive contribution to the variance; both are
  summed. This assumes independent atom errors.
- **Attention readout** (dipole, homo, lumo, gap, r2): a weighted average of atom
  vectors, then one network per property.
- 613,149 parameters. Variances use softplus plus a floor of 1e-6.

## 5. Targets and loss

The model predicts y' = (y - reference - mean) / std. For u0, u298, h298 and g298 the
reference is a linear fit on the counts of H, C, N, O and F; for the other eight it is
zero. Variances are converted back by multiplying by std squared.

Loss: mean squared error for 5 epochs, a 5-epoch blend, then the Gaussian negative
log-likelihood 0.5 (log 2 pi + log var + (y' - mu)^2 / var), averaged over molecules
and properties. The squared-error phase lets the means settle before the variances
train.

## 6. Training

AdamW (weight decay 1e-5), learning rate 1e-3 after a 3-epoch linear warm-up, cosine
decay to 1e-6, gradient norm clipped at 5, batch 64, 100 epochs. The checkpoint with
the lowest mean standardised validation MAE is kept. Seven runs: E0-E4 (full model,
seeds 0-4), G0 (equal gate), S0 (size split). Options and settings were compared on
validation with short runs (`results/training/summary.md`).

## 7. Uncertainty (Q1)

- **Deep ensemble:** mean of the five means; variance = average predicted variance +
  variance of the five means (divided by M).
- **Negative log-likelihood** is reported in standardised units.
- **Coverage:** share of targets inside mean ± z sigma (Gaussian).
- **Split conformal:** on cal, score s = |y - mean| / sigma; q is the
  ceil((n + 1) level)-th smallest score; the interval is mean ± q sigma. It covers a
  new molecule with at least that probability **on average**, if calibration and test
  molecules are exchangeable. It is not a guarantee for each molecule or subgroup.
- **Usefulness:** Spearman correlation of sigma with absolute error, and the error left
  after removing the most uncertain molecules, against removal by true error (oracle).

QM9 targets are computed values, so predicted variance mostly reflects what the model
cannot fit, not measurement noise.

## 8. Explanations (Q2)

500 random test molecules, the same for every method and member.

- **Gate weights:** averaged over atoms, then molecules.
- **Occlusion:** one stream's gate logit is removed before the softmax, so the other
  weights renormalise. Measured: change of the prediction and of the error.
- **Integrated Gradients** on node features, from an all-zero baseline:
  a = x times the integral over t from 0 to 1 of the gradient at t x, computed with the
  midpoint rule. The attributions must add up to f(x) - f(0) (completeness) within 5%
  of that change or 0.01 standard deviations; steps start at 256 and double up to 2048.
- **Removal test (faithfulness):** set the features of the top-ranked atoms to the
  baseline and compare the change with removing random atoms, and heavy atoms first.
- **Randomised weights (sanity):** replace the heads, then also fusion and pooling,
  then everything. Explanations of a useful method should change.
- **Stability:** rank correlation between pairs of members.

## 9. Size shift (Q3)

S0 is evaluated on small_test and large_test, with conformal multipliers from
small_cal. One model, so predicted variance only. S0 is compared with itself, not with
the main models, which saw different and more data.

## 10. Limitations

- **Net charge:** QM9 properties are for neutral molecules, but the formal charges in
  `gdb9.sdf` give 18.7% of the main train, val and test molecules a net charge. Formal
  charges, MMFF94 charges and electrostatic terms copy them. Found after training and
  not repaired (`results/data_check/summary.md`).
- A 3/5 subset and its own calibration set: not comparable with published QM9 results.
- 100 epochs on a laptop GPU; the error was still falling slowly.
- Five seeds for the ensemble; one run each for G0 and S0.
- A switched-off stream is an input the model never trained on.
- Integrated Gradients covers atom features, not edges or geometry; the zero baseline
  is a choice, and the removal test uses the same baseline, which favours it.
- Stream rankings have only four items, so their correlations are coarse.
- Coverage within subgroups was not measured. Only one kind of shift was tested.
- Explanations for the size shift (the causes of the failure) are untested hypotheses.
