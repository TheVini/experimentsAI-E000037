# E000037 — Structured heads against a dense head with 1k, 2k and 5k training images (CIFAR-10)

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000037 |
| Techniques | Walsh-Hadamard head, quaternion head, log-domain head, max-plus head, few-data subsamples, interaction test, independent tuning draws, equivalence testing (TOST) |
| References | [1], [2], [3], [4] |
| Pros / cons | + Pre-registered interaction test with 10 seeds, paired subsamples and independent tuning per (size, arm): the WHT head gains 1.52 pp over the dense head at 1000 images and loses 1.29 pp at 5000 (I = +2.81 pp, CI [+2.18, +3.43], Holm p < 0.0001), so the data-size dependence is real for this head; 0 of 150 final runs and 0 of 180 tuning trials diverged; the tuning gives the same ordering as the final runs (WHT best at 1000 images by validation accuracy, dense best at 5000); The quaternion and log-domain heads stay within about 1.3 pp of the dense head at every size, with 2 to 8 times fewer head parameters, which bounds what the structure costs / − The WHT head's advantage is 1.5 pp at 1000 images, a narrow setting, and it turns into a 1.3 pp loss at 5000 images, so no practical gain is shown at realistic training sizes; The quaternion verdict is inconclusive (I = +0.82 pp, TOST p = 0.20); a larger sample or a wider margin would be needed to call it; The max-plus head loses 7 to 10 pp at every size; its best learning rates (0.0084 to 0.0092) are near the top of the searched range (0.01), so its tuning may be incomplete; One dataset, one jointly trained trunk, 1500 steps for every size, and a 5000-image validation pool used for tuning, which is more validation data than a real few-data setting has |
| Potential benefits | Shows where a fixed Walsh-Hadamard classifier head helps (about 1000 images of CIFAR-10) and where it hurts (5000 images), so a structured head can be chosen by data size instead of by habit |
| Processing time | 04:12:39 |
| Conclusion | H1 is supported for the Walsh-Hadamard head and not for the quaternion head. The interaction I = d(1000) - d(5000), where d is the per-seed accuracy of the structured head minus the dense head, is +2.81 pp for the WHT head (95% CI [+2.18, +3.43], Holm p < 0.0001, verdict difference): the WHT head is +1.52 pp better than the dense head at 1000 images and -1.29 pp worse at 5000 (2000 images: -0.06 pp). For the quaternion head I = +0.82 pp (CI [+0.36, +1.27], Holm p = 0.0017, TOST p = 0.20): inconclusive, because it is neither equivalent within +-1.0 pp nor beyond the 1.0 pp margin. Exploratory: the log-domain head shows I = +1.05 pp and the max-plus head is 7 to 10 pp worse than the dense head at every size (I = +2.99 pp only because it loses less at 1000 images). No run diverged. All numbers are for one convolutional trunk on CIFAR-10 subsets with 10 seeds per cell. |
| Concluded on | 2026-12-25 |
| Fields that may benefit | efficient neural networks, structured matrices, low-data learning |
| Relevance at conclusion | 2.28 |
| Relevance at last commit | 2.28 |
| DOI (Zenodo) | [10.5281/zenodo.25643958](https://doi.org/10.5281/zenodo.25643958) (all versions); v1.0.0: [10.5281/zenodo.25643959](https://doi.org/10.5281/zenodo.25643959) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000037](https://huggingface.co/datasets/Vigomba/experimentsAI-E000037) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-25 · ERS at conclusion: 2.28 · ERS at last commit: 2.28 · Total processing time: 04:12:39 (sum of all run durations in `logs/runs.jsonl`, smoke tests included; three groups ran in parallel, so the wall time was about 1 h 26 min) · New experiment (queue of 2026-12-25) · Plan pre-registered by commit `0072b61` (pushed to `origin/exp/E000037` before the first tuning run).

## 1. Intention and hypothesis

At full CIFAR-10 size (E000013, E000031) the Walsh-Hadamard (WHT) and quaternion heads trail or match a dense head within about 1 pp, with 2–8× fewer head parameters. A head with fewer free parameters could overfit less when the training set is small, so the structured heads might lose less relative to dense (or even gain) at 1k–5k images. The question is whether the gap to dense depends on the size of the training set.

- **Setup.** Shared convolutional trunk of E000013/E000031 (4 conv blocks, 128 features) + swappable 2-layer head of width 256 + linear classifier; arms `dense`, `wht`, `quat`, `logmix`, `maxplus` (the five head families of E000031, AdamW only). Training sets: random subsamples of 1000, 2000 and 5000 training images, 1500 optimizer steps (batch 128) for every size (smaller sets see more epochs), random-crop and flip augmentation, bf16, OneCycle schedule. Test: the 10 000 CIFAR-10 test images.
- **Primary metric:** test accuracy (%) after 1500 steps; 10 seeds per (size, arm), each seed an independent training subsample, the same subsample for all arms inside a size (pairing by seed).
- **Confirmatory family (Holm over 2, two-sided, TOST margin ±1.0 pp):** for f in {`wht`, `quat`}, d_f(n) = accuracy(f) − accuracy(dense) per seed, and the interaction I_f = mean d_f(1000) − mean d_f(5000) (Welch on the two sets of 10 per-seed differences). I_f > 0 means the structured head loses less (or gains more) with few data. Rule: Holm-significant and |I_f| ≥ 1.0 pp → difference; TOST significant → equivalent; otherwise inconclusive.
- **H1:** at least one I_f differs from 0 by at least 1.0 pp. **H0:** both are equivalent within ±1.0 pp. The direction expected (I > 0) is not the hypothesis: a negative interaction (structure hurts more with few data) counts as a difference too.
- **Exploratory (no correction):** d_f(n) at each size and family (Welch), the 2000-image size, I_f for `logmix` and `maxplus`, tuning summary (best and median validation accuracy per cell), divergence counts, seconds per run.
- **Expectation written before the run:** the WHT head, with 256+256 head parameters per layer, overfits less and shows I > 0 of about 1–2 pp; quaternion about 0–1 pp; max-plus is expected to lose more at every size.
- **Source of the question / literature (two real searches, 2026-12-25):** structured layers (Monarch, BTT, Kronecker) are studied for compute efficiency and need learning rates matched to their structure (Qiu et al. 2406.06248); quaternion low-displacement-rank layers target edge efficiency (2601.05379); NdLinear states that restricting the form reduces overfitting when data are scarce (2503.17353) but does not benchmark it on a CIFAR-10 subset. No study of structured classifier heads on small CIFAR-10 subsets was found.

## 2. Methodology

### 2.1 Data
CIFAR-10 (60 000 images; about 163 MB, torchvision download on first use). A fixed pool of 5 000 training images (pool seed 12345) is the validation set used only for tuning and never for training; the training subsample of a given (size, seed) is drawn from the other 45 000 images with a generator seeded by (size, seed). Final seeds 0–9 and tuning seeds 1000–1002 therefore use different subsamples; the images of tuning and final subsamples may overlap, because both come from the same 45 000-image pool.

### 2.2 Training and tuning (fixed before the first run, `configs/search_space.yaml`)
AdamW; 12 random-search trials per **(size, arm) cell** of learning rate in [3e-4, 1e-2], weight decay in [1e-5, 0.1] and head-init multiplier in [0.1, 3] (the E000031 ranges), **independent random draws per cell**, each **as long as the final run (1500 steps)**, tuning seed 1000; the **3 best trials are re-run with tuning seeds 1001 and 1002** (each its own subsample); the winner has the best mean validation accuracy over its three seeds; then 10 final seeds (0–9) on the test set. Every arm tunes the same 3 hyperparameters.

### 2.3 Statistics
Welch two-sided on the per-seed paired differences d_f(1000) and d_f(5000) (independent subsamples across sizes), 95% CI, Holm over the 2 confirmatory interactions, TOST margin ±1.0 pp (chosen from the seed SD of E000031, about 0.3–0.5 pp at full size; at 1k images the SD is expected to be larger, which lowers power).

### 2.4 Reproduce
```bash
cd experiments/E000037-structured-heads-few-data
uv sync --frozen && bash scripts/reproduce.sh
```
Downloads CIFAR-10 on first use.

### 2.5 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12 (managed); torch as in `uv.lock`. Not bit-deterministic. Seconds per run are indicative (parallel groups).

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`), following the pre-registered plan. The run was not interrupted; 0 of 150 final runs and 0 of 180 tuning trials diverged. Seconds per run were not a measured outcome.

### 3.1 Test accuracy by training size

| Arm | 1000 images | 2000 images | 5000 images |
|---|---|---|---|
| dense | 56.74 ± 0.89 | 66.14 ± 0.86 | 74.78 ± 0.72 |
| wht | 58.26 ± 0.67 | 66.08 ± 0.61 | 73.49 ± 0.42 |
| quat | 57.27 ± 0.70 | 65.61 ± 0.54 | 74.48 ± 0.43 |
| logmix | 57.13 ± 0.79 | 64.81 ± 0.35 | 74.11 ± 0.52 |
| maxplus | 49.77 ± 1.42 | 59.57 ± 1.06 | 64.82 ± 0.88 |

### 3.2 Difference to the dense head, per size (exploratory, uncorrected)

d = accuracy of the structured head minus accuracy of the dense head, per seed (paired subsamples), mean and 95% CI.

Structured head minus dense head, per-seed difference d (pp), mean [95% CI] (Welch, uncorrected; exploratory per size)

| Family | 1000 | 2000 | 5000 |
|---|---|---|---|
| wht | +1.52 [+0.77, +2.26] | -0.06 [-0.76, +0.65] | -1.29 [-1.85, -0.72] |
| quat | +0.52 [-0.23, +1.28] | -0.53 [-1.22, +0.15] | -0.29 [-0.86, +0.27] |
| logmix | +0.38 [-0.41, +1.18] | -1.33 [-1.97, -0.69] | -0.66 [-1.26, -0.07] |
| maxplus | -6.97 [-8.10, -5.84] | -6.57 [-7.48, -5.66] | -9.96 [-10.72, -9.20] |

### 3.3 Confirmatory interaction

Interaction I = d(1000) − d(5000) (pp; > 0: structured head loses less with few data). Confirmatory: wht, quat (Holm over 2, TOST ±1.0 pp).

| Family | I (pp) | 95% CI | p (raw) | p (Holm) | p (TOST) | verdict |
|---|---|---|---|---|---|---|
| wht | +2.81 | [+2.18, +3.43] | 0.0000 | 0.0000 | 1.0000 | difference |
| quat | +0.82 | [+0.36, +1.27] | 0.0017 | 0.0017 | 0.2033 | inconclusive |
| logmix (exploratory) | +1.05 | [+0.37, +1.72] | 0.0046 | - | 0.5574 | - |
| maxplus (exploratory) | +2.99 | [+1.72, +4.25] | 0.0001 | - | 0.9980 | - |

**Reading by the pre-registered rule** (Holm-significant and |I| ≥ 1.0 pp: difference; TOST significant: equivalent; otherwise inconclusive): **WHT: difference** (I = +2.81 pp, the head gains with few data and loses with more); **quaternion: inconclusive** (I = +0.82 pp is Holm-significant but below the 1.0 pp margin and not equivalent within it, TOST p = 0.20). H1 is supported through the WHT head. The expectation written before the run (WHT I of about 1 to 2 pp, quaternion 0 to 1 pp, max-plus losing at every size) was met for quaternion and max-plus; the WHT interaction came out larger than expected (+2.81 pp), half of it from the loss at 5000 images (-1.29 pp), which the expectation did not anticipate.

### 3.3b Tuning summary

Tuning: best validation accuracy / median over 12 trials (diverged trials)

| Arm | 1000 | 2000 | 5000 |
|---|---|---|---|
| dense | 57.6 / 56.0 (0) | 66.6 / 64.2 (0) | 75.9 / 74.1 (0) |
| wht | 58.3 / 57.4 (0) | 66.8 / 65.4 (0) | 73.9 / 72.5 (0) |
| quat | 57.6 / 56.6 (0) | 66.9 / 65.6 (0) | 74.6 / 73.3 (0) |
| logmix | 56.7 / 54.8 (0) | 65.5 / 64.3 (0) | 74.5 / 73.1 (0) |
| maxplus | 49.4 / 36.4 (0) | 61.3 / 51.2 (0) | 67.1 / 47.6 (0) |

#### Exploratory and unexpected findings
- The WHT head is the only structured head that beats the dense head at any size (+1.52 pp at 1000 images); at 2000 images it is tied (-0.06 pp) and at 5000 it is worse (-1.29 pp), so the sign of the effect changes with the training size.
- The log-domain head has I = +1.05 pp (exploratory): -1.33 pp at 2000 images and -0.66 pp at 5000, +0.38 pp at 1000 (CI includes 0).
- The max-plus head is 6.6 to 10.0 pp worse at every size; its apparent interaction comes from losing less at 1000 images, not from a gain.
- The dense head's tuned weight decay differs by size (0.0001 at 1000 images, 0.082 at 2000, 0.0073 at 5000): the best configuration is not stable across sizes, which is expected with 12 trials but weakens any reading of single cells.
- The best max-plus learning rates (0.0084 to 0.0092) are near the upper edge of the range (0.01).

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** The 10 seeds vary the training subsample (which 1000, 2000 or 5000 images), the initialization and the order of augmentation, on one fixed 5 000-image validation pool and one fixed test set (there is no random train/validation/test split to vary), so the intervals describe subsample and initialization variance for CIFAR-10 only.
- **Tuning.** 12 trials per (size, arm) cell with independent draws, tuning as long as the final run, 3 tuning seeds for the best candidates, the same 3 hyperparameters per arm. Tuning on a 5 000-image validation set while training on 1 000 images is generous to every arm equally but is not a realistic few-data protocol, where validation data would also be scarce. A winner at the edge of a range is reported.
- **Compute.** Equal optimizer steps and batch size for all sizes and arms; structured heads cost fewer operations per step in theory, but the implementation uses dense matmuls for the WHT; time per run is not a claim.
- **Fixed settings.** The trunk, the head width (256), the schedule shape, the augmentation, the 1500 steps and the optimizer (AdamW only; Muon excluded to avoid a second factor) are fixed, not tuned. 1500 steps is about 150 epochs at 1000 images and 38 epochs at 5000; a different step budget could move the interaction.
- **Power.** With 10 seeds and a seed SD of about 0.7–1.5 pp at 1000 images, an interaction of 1 pp is detectable only if the SD is at the low end; an inconclusive verdict is a possible and informative outcome.
- **Multiple comparisons.** Holm over the 2 confirmatory interactions; per-size differences, the other two families and 2000 images are exploratory.
- **Pre-registration.** Plan committed and pushed before the first tuning run; hash in `experiment.yaml`.
- **Scope.** One dataset, one trunk, two-layer heads of width 256 on 128-dimensional features from a trunk trained jointly with the head (not a frozen pretrained trunk); no larger models, no other few-data methods.
- **Results-time caveats.** The interaction compares sizes whose tuned configurations differ; the WHT contrast changes sign inside the range, and with 10 seeds per cell and a seed SD of 0.4 to 1.4 pp the single-size intervals are wide for the 2000-image cell; the quaternion verdict is inconclusive, not a null. The max-plus winner learning rates are near the top of the range.

### 3.5 Findings registered
- **F-137 (positive):** the WHT head's advantage over the dense head depends on the training size: +1.52 pp at 1000 images, -1.29 pp at 5000 (interaction +2.81 pp, Holm p < 0.0001).
- **F-138 (null):** the quaternion head's interaction (+0.82 pp) is inconclusive: neither beyond the 1.0 pp margin nor equivalent within it.
- **F-139 (negative):** the max-plus head is 6.6 to 10.0 pp worse than the dense head at every size.

## 4. Paper draft

**Abstract.** A head with fewer free parameters could overfit less when the training set is small, but structured classifier heads had been compared with dense heads only at full dataset size. We train a shared convolutional trunk with a dense head or a Walsh-Hadamard (WHT), quaternion, log-domain or max-plus head on random subsamples of 1000, 2000 and 5000 CIFAR-10 images (10 seeds per cell, 12 independent tuning trials per cell, 1500 steps for every size). The WHT head's advantage over the dense head shrinks with training size: +1.52 pp at 1000 images, -1.29 pp at 5000 (interaction +2.81 pp, 95% CI [+2.18, +3.43], Holm p < 0.0001). The quaternion head's interaction (+0.82 pp) is inconclusive and the max-plus head is 7 to 10 pp worse at every size. The effect is limited to one trunk and one dataset.

**Discussion.** The pre-registered idea was that heads with fewer free parameters overfit less on small training sets. It holds for the Walsh-Hadamard head at 1000 images, where it is 1.5 pp better than the dense head, and it reverses by 5000 images, where the same head is 1.3 pp worse; the data-size dependence of the WHT head is therefore real, but its sign is not constant, so "fewer parameters help with less data" is a statement about one end of the range, not about structured heads in general. The quaternion head's interaction is small and the data cannot call it; the log-domain head's is of similar size, but its single-size differences are mostly negative (a loss that shrinks with fewer data). The max-plus head is far worse at every size and is not a few-data remedy. Limits: one dataset, one jointly trained trunk, one head width, a 5000-image validation pool for tuning, and 1500 steps for every size.

**Conclusion.** A fixed Walsh-Hadamard classifier head is a small-data option (about 1000 CIFAR-10 images) and a mild handicap at 5000; other structured heads showed no consistent few-data advantage.

## 5. Relevance score

Both dates: 2026-12-25. Scored from scratch for this experiment against the rubric anchors (N: "known method on a new dataset" = 1, "combination not found in a documented literature search" = 3, here an extension of known heads to a new training-size axis scored 2; A: "no measurable practical gain" = 0, "gain only in a narrow toy setting" = 1; C: "active topic" = 3). Hand computation: 0.25·2.0 + 0.25·3.0 + 0.15·3.0 + 0.10·1.25 + 0.15·1.0 + 0.10·3.0 = 0.500 + 0.750 + 0.450 + 0.125 + 0.150 + 0.300 = 2.275, rounded half-up to ERS = **2.28** (N 2.0, E 3.0, R 3.0, TRL 3 -> T 1.25, A 1.0, C 3.0).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 2.0 | Structured layers are studied for compute efficiency (2406.06248) and NdLinear states that structure reduces overfitting with scarce data (2503.17353), but the two 2026-12-25 searches (snippet-level) found no comparison of structured classifier heads on CIFAR-10 subsets of 1000 to 5000 images: an extension of known structured heads to a new training-size axis. |
| E evidence | 3.0 | 10 seeds per (size, arm) cell with paired subsamples and independent 12-trial tuning per cell; the WHT interaction is +2.81 pp (CI [+2.18, +3.43], Holm p < 0.0001) and is confirmed as a difference, but the quaternion interaction (+0.82 pp, TOST p = 0.20) is inconclusive and everything rests on one dataset and one trunk. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first tuning run (commit 0072b61); one-command script; CIFAR-10 downloads automatically; 4.2 h of summed run time (about 1.4 h wall) on one consumer GPU, three parallel groups; no clean-clone run and no third-party reproduction. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory comparison on CIFAR-10 subsets with a small CNN; no application. |
| A applicability | 1.0 | Practical gain: narrow; a fixed WHT head helps by 1.5 pp only at 1000 images and costs 1.3 pp at 5000, so it is usable as a small-data option, not as a general head. |
| C timeliness | 3.0 | Structured layers and efficient heads are an active topic (several 2025-2026 papers in the searches, on Monarch, Kronecker and quaternion layers); few-data regimes are less central. |

Search queries: "structured weight matrices Hadamard quaternion layers low-data regime small training set generalization compared to dense layers"; "structured layers Hadamard Fastfood circulant small training set data-limited regime classifier head comparison dense".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-25: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000027-r2 | 2.5 | 4.0 | 3.0 | 3 | 1.25 | 2.0 | 3.5 | 2.85 |
| E000028 | 2.5 | 3.5 | 2.5 | 3 | 1.25 | 1.5 | 4.0 | 2.63 |
| E000029 | 2.0 | 3.5 | 2.5 | 3 | 1.25 | 2.0 | 4.0 | 2.58 |
| E000030 | 1.5 | 4.0 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.40 |
| E000031 | 2.5 | 3.0 | 3.0 | 3 | 1.25 | 1.0 | 3.5 | 2.45 |
| **E000037 (this)** | 2.0 | 3.0 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.28 |

- WARN: R: sentence identical to E000031: "no clean-clone run and no third-party reproduction...."

<!-- END:ers-validation -->

## 6. References
1. Qiu et al. Compute Better Spent: Replacing Dense Layers with Structured Matrices (arXiv:2406.06248).
2. EdgeLDR: quaternion low-displacement-rank layers (arXiv:2601.05379).
3. NdLinear (arXiv:2503.17353).
4. E000002, E000013 and E000031 (this repository), parents.
