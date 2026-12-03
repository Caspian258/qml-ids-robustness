# Supplement

Supplementary material for the paper *Quantum Error Mitigation and Adversarial
Robustness of a Variational Quantum Intrusion Detector Under Device Noise*
(M. Villagómez Román, 2026). The paper cites this file as "supplement".
All numbers are on the evaluation set unless stated otherwise.

## S1. Additional checks

### ZNE with an equal total of shots

We repeated the ZNE configurations with 1,365 shots per noise factor (4,095 in
total), after an external review and with a rule written before the run. The
three statements on ZNE in Section V-B of the paper keep their direction, and
the gaps grow.

- At λ = 16, readout plus Richardson ZNE has an AUC of 0.719, against 0.789 for
  readout alone (0.767 with three times the shots).
- At λ = 16, ZNE alone has an AUC of 0.686, against 0.764 without QEM.
- At λ = 0, the floor of readout plus Richardson ZNE rises from 0.008 to 0.014.

### Saturation of the unconstrained attack

The score is a polynomial of degree one in the cosine and the sine of each
angle, and the angles cannot leave [0, π]. For about a quarter of the detected
attacks, the score may have no value below the threshold inside the box.

A dense grid of 41 points per axis inside the box of each detected attack,
refined by PGD (post hoc), gives these results:

- It evades one more flow than PGD on the validation subsample (0.764 vs.
  0.763) and none on the evaluation set (0.768).
- For the flows that it does not evade, the lowest score found stays at least
  0.07 above the threshold (median 0.20).

### Fixed denominator

Over all 2,438 attacks, TPR_clean − TPR_attack with readout mitigation at
ε = 0.372 is 0.515 at λ = 0 and 0.144 at λ = 24 with shots. Its exact value
rises from 0.558 to 0.595.

### Global depolarizing reference

With exact values, no decision and no ASR changes with p.

With 4,096 shots, the ASR of the unconstrained attack at ε = 1 is:

- 0.769 at p = 0;
- 0.752 at 1 − p = 1/8;
- 0.571 at 1 − p = 1/16;
- 0.290 at 1 − p = 1/32.

The drop starts when the median signal |z_p| (0.015 at 1 − p = 1/16) reaches
the bound on the shot error in z (0.0156). The clean AUC falls with it (0.799
to 0.666).

### Evasions of the random forest

- With the default random forest at ε = 1, the 21 × 21 grid alone evades 0.528
  of the detected attacks, and the union of searches at least 0.572 (post hoc).
- Of these evasions, 761 need only padding (median 66 added bytes) and 374 only
  a delayed acknowledgement (median 48 ms).
- The random forest trained on 80,648 rows is evaded in at least 61% at ε = 1,
  and in 54% already at the smallest budget (ε = 0.0844).
- On the 2,151 attacks that all three models detect, the ASR is 0.000 for the
  VQC and the logistic regression and 0.56 for the random forest.

### Matched FPR

At its coverage point, the VQC flags 67% of normal traffic, the logistic
regression 30% and the random forest 15%. The populations of detected attacks
are therefore not comparable, so we repeated the attack at a validation FPR of
0.15. This is the only value where all three models are well matched: the
random forest cannot reach an FPR above 0.22.

| Model | TPR | ASR of B | ASR without tied group |
|---|---|---|---|
| VQC | 0.49 | 0.013 | 0.013 |
| Logistic reg. | 0.51 | 0.345 | 0.002 |
| Random forest | 0.93 | 0.531 | — |

ε = 1, grid 21 × 21.

For the logistic regression, 424 of its 426 evasions are flows with the same
`dbytes`, `dmean` and `tcprtt`. They differ only in `sbytes`, and the threshold
falls inside this group, less than 0.004 in logit from them, so any padding
crosses it. The VQC evasions are 16 flows in 9 groups, with no such cluster.
This analysis of the group is post hoc.

### Repeated inputs

One group of 166 identical Generic attacks, with input (0.333, 0, 0, 0), moves
the rates over rows in opposite directions:

- It evades the random forest, so it raises its rate over rows (0.572 vs. 0.490
  over vectors).
- It does not evade the VQC under the unconstrained attack, so it lowers that
  rate (0.768 vs. 0.923 over vectors at ε = 1; 0.589 vs. 0.707 at ε = 0.372).

Over distinct vectors, the unconstrained attack is therefore even stronger
against the VQC. Per-family rates for the Generic family depend on almost one
vector.

On test, one group of 511 identical Generic attacks gives n_eff = 43 for the
attacks that the VQC detects.

### Tuned models

- The tuned logistic regression (C = 0.1, AUC 0.841) is not evaded (0 of 2,309
  detected attacks). Our rule, written before the run, said that the conclusion
  of RQ3 does not depend on tuning if this rate stays at most 0.01. It holds.
- The tuned random forest (maximum depth 8, AUC 0.963) is evaded in 0.109 by the
  21 × 21 grid. The rule asked for at least 0.20 for a tree model to count as
  still evadable, so by this rule and this grid, tuning changes the verdict.
  The grid is coarse at ε = 1, however: the post-hoc union of searches evades
  at least 0.297. That is above 0.20 over rows, but not over distinct vectors
  (0.172).
- A tuned gradient-boosting model (AUC 0.963) is evaded in at least 0.363.

### Other results

- Phase 1: more layers help very little (validation AUC 0.815 and 0.819 with
  L = 2 and 3).
- Without QEM, the asymmetric readout error changes the exact detector in a
  direction that depends on the device. At λ = 24 the exact AUC is 0.823 on
  FakeCairoV2 and 0.746 on FakeBrisbane. With shots, both fall (0.661 and
  0.584).
- FakeCairoV2 with shots, at λ = 24: the excess of the unconstrained attack at
  ε = 1 is 0.13–0.19.
- Test subsample:
  - Without noise, the FPR at the coverage point is 0.79.
  - With exact values and readout mitigation, the ASR at ε = 0.372 rises from
    0.582 to 0.620 between λ = 0 and λ = 24.
  - With shots at λ = 24, the ASR of the unconstrained attack at ε = 1 is
    0.302, with an AUC of 0.599 and an FPR of 0.872.

## S2. Decisions taken after seeing results

- We decided to measure A(p) and R(p) on a new evaluation set, not on test,
  after seeing the Phase 1 test results (2026-10-28). The shift between the
  official train and test partitions would be confused with the effect of
  noise.
- Our plan was to report A(p) as the F1-score at the coverage point. After
  seeing the results (2026-11-01), we changed it to the clean AUC with the FPR.
- We chose ε = 0.372 for the main robustness figure after seeing the results.
  It is the grid value with the ideal validation ASR closest to 0.5.
- We wrote down the exclusion of TTL from the VQC input after the full-feature
  baselines were scored on test (2026-10-27).
- Nine analyses are post hoc:
  1. the breakdown of the random-forest evasions by feature (the "union of
     searches");
  2. a readout diagnostic on FakeCairoV2;
  3. a margin check of the logistic regression at matched FPR;
  4. the rates over distinct input vectors with the effective sample size;
  5. the description of a usable detector;
  6. the paired test of the adaptive cell with mitigated readout;
  7. the dense grid search for the saturation of the unconstrained attack;
  8. the union of searches against the tuned tree models;
  9. the paired bootstrap of the main differences between QEM configurations.
- Five experiments were added after earlier results or reviews. All five had
  their decision rules written before the run.
  - The adaptive attack was added after the FakeCairoV2 results.
  - Its fourth cell was added after an internal review of the paper.
  - The tuned classical models, the evaluation of the adaptive attack with
    shots, and ZNE with an equal total of shots were added after an external
    review.
  - The paired bootstrap was added after a second external review.

### Use of the test data

We scored test data three times: the full-feature classical baselines on the full clean test set (2026-10-27), the Phase 1 models on the 10,000-row test subsample (2026-10-28), and the final noise and attack run on the same subsample (2026-10-30). We took design decisions between these runs. The final run had a protocol and four replication criteria committed before it, but the criteria were written after we had seen the evaluation-set results and the Phase 1 test scores. It is therefore a replication check on a previously used subsample, not a clean held-out test. The FakeCairoV2 run and the adaptive attack use the evaluation set only.

## S3. Additional figures

All figures are in `results/figures/` (PDF and PNG) and are regenerated with
`python -m scripts.reproduce_figures`.

| File | Content |
|---|---|
| `asr_vs_eps` | ASR of the unconstrained transfer attack against ε, one curve per λ (FakeBrisbane, readout mitigation, policy R; solid: 4,096 shots, mean ± s.d. over 5 shot seeds; dotted: exact). The exact curves almost overlap; with shots, the ASR falls only at λ = 16 and 24. |
| `zne_only` | ZNE without readout mitigation, Richardson and linear fits, with the same four panels as `r_of_p`. Same pattern, with a higher floor for the Richardson fit. |
| `asr_by_family` | ASR of the unconstrained attack by attack family at ε = 0.372 and ε = 1. Rates for the Generic family depend on almost one input vector. |
| `classical_control` | Feasible attack B against the VQC, the logistic regression and the random forest: (a) at each model's own coverage threshold, against ε; (b) at a validation FPR of 0.15, 0.30 and 0.67. Hollow markers: the validation FPR stays more than 0.02 below the target (logistic regression at 0.67: 0.606; random forest at 0.30 and 0.67: 0.219), so only 0.15 compares the three models. |
