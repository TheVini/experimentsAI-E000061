# E000061 — Ternary penalty against width and depth with Muon and AdamW (extends E000029)

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000061 |
| Techniques | ternary weights (absmean, straight-through), Muon optimizer, model width scaling, model depth scaling, small transformer, independent tuning draws |
| References | [1], [2], [3], [4] |
| Pros / cons | + Ternary hidden weights cost 5.0% (AdamW) and 5.2% (Muon) of the loss at d = 128 and 4 layers, and 0.3% (AdamW, CI includes 0) and 1.4% (Muon) at d = 384: the penalty shrinks with width under both optimizers; The penalty also falls with depth at d = 128: 7.3-7.7% at 2 layers, 4.4-4.6% at 8 layers (difference -0.052 and -0.055 nats/char, Holm p < 0.0001 for both); Muon does not diverge in any of the 240 final runs, and the full-precision Muon arm is better than AdamW in every cell, so the pre-registered comparison is not an artefact of a failed arm / − The pre-registered primary test is inconclusive: Muon's slope is not steeper than AdamW's (difference +0.0024, CI [-0.0083, +0.0136]); no equivalence margin was set, so the null is not shown; The penalty is not monotone in width inside single cells (AdamW: 0.023 at d = 192, 0.043 at d = 256), so cell-level differences between the optimizers (-0.020 to +0.024 nats/char) are within the tuning noise of a 12-trial search; One text, character level, 1 500 steps, 0.84-7 M parameters: a small-scale extension of E000029, not evidence for billion-parameter models |
| Potential benefits | Gives a planning number for small ternary models (the loss cost of ternary hidden layers falls from about 5% to about 1% when d goes from 128 to 384 and from 7% to 4.5% from 2 to 8 layers) and says that switching to Muon is not a way to shrink it |
| Processing time | 16:43:28 |
| Conclusion | H1 is not supported: with 24 arms, 12 independent tuning trials of 1 500 steps per arm and 10 seeds per cell, the ternary penalty shrinks with width at about the same rate under Muon and AdamW (slope per doubling of d from 128 to 384 at 4 layers: -0.0401 and -0.0425 nats/char; difference +0.0024, 95% bootstrap CI [-0.0083, +0.0136]), so Muon does not shrink the penalty faster. Both optimizers show the penalty falling with width (relative penalty 5.0% to 0.3% under AdamW, 5.2% to 1.4% under Muon) and with depth at d = 128 (2 to 8 layers: -0.052 and -0.055 nats/char, both Holm p < 0.0001), but the penalty is not monotone in width in single cells and no equivalence was pre-registered. |
| Concluded on | 2026-12-25 |
| Fields that may benefit | efficient language models, low-precision training |
| Relevance at conclusion | 2.25 |
| Relevance at last commit | 2.25 |
| DOI (Zenodo) | [10.5281/zenodo.25644015](https://doi.org/10.5281/zenodo.25644015) (all versions); v1.0.0: [10.5281/zenodo.25644016](https://doi.org/10.5281/zenodo.25644016) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000061](https://huggingface.co/datasets/Vigomba/experimentsAI-E000061) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-25 · ERS at conclusion: 2.25 · ERS at last commit: 2.25 · Total processing time: 16:43:27 (sum of all run durations in `logs/runs.jsonl`, smoke tests included; arms ran in three parallel groups, so the wall time was about 6.6 h) · New experiment (queue of 2026-12-24) · Plan pre-registered by commit `b62aff1` (pushed to `origin/exp/E000061` before the first tuning run).

## 1. Intention and hypothesis

E000029 trained a character-level GPT (4 layers) at four widths (d = 32, 64, 128, 256) with ternary or full-precision hidden weights, under AdamW and Muon. The ternary loss penalty fell with width, faster with Muon (slope difference −0.023 nats/char per doubling), but the full-precision Muon model had stopped improving between d = 128 and d = 256, and the Muon-minus-AdamW penalty difference changed sign with width (E000029, F-073 to F-075). Two limits were written down: only four widths and one depth, and a short tuning proxy (750 steps for 1 500-step final runs) with draws shared between arms. This experiment adds two widths (192, 384), two depths (2 and 8 layers at d = 128) and repeats d = 128 and d = 256 with a stricter tuning protocol, so that all cells of the width sweep and the depth sweep use the same protocol.

- **Cells (6):** (d, layers) = (128, 4), (192, 4), (256, 4), (384, 4), (128, 2), (128, 8). Each cell has four arms: `fp_adamw`, `fp_muon`, `tern_adamw`, `tern_muon` (24 arms), as in E000029. Ternary = absmean ternary weights with straight-through estimator on the 4·layers hidden matrices; embeddings, LayerNorm and the output layer stay in full precision. Muon on the hidden matrices (latent weights in the ternary case), AdamW with `aux_lr` on the rest; AdamW arms use AdamW everywhere.
- **Penalty:** mean test loss of the ternary arm minus the full-precision arm, same optimizer, same cell (nats per character).
- **H1 (primary, one comparison):** with S_opt the least-squares slope of the penalty on log2(width) over d ∈ {128, 192, 256, 384} at 4 layers, **S_muon − S_adamw < 0** (95% percentile bootstrap CI upper limit below 0). **H0:** S_muon − S_adamw ≥ 0 or the CI includes 0.
- **Secondary (Holm over 2, two-sided bootstrap p):** the depth effect on the penalty at d = 128, D_opt = penalty(8 layers) − penalty(2 layers), is different from 0 for AdamW and for Muon.
- **Exploratory:** penalty and relative penalty in every cell, Muon − AdamW penalty per cell, whether the sign change seen in E000029 repeats, protocol check (this experiment minus E000029 for the cells d = 128 and 256 at 4 layers), seconds per run.
- **Expectation written before the run:** the penalty keeps falling with width up to d = 384 and rises with depth (more ternary layers accumulate more quantization error); no direction is predicted for the optimizer slope difference at the wider range, because the E000029 difference was partly a saturation effect.
- **Source of the question / literature (two real searches, 2026-12-24):** small BitNet models need about twice the hidden size to match 16-bit (Nielsen and Schneider-Kamp, 2411.05882); ternary scaling laws at billions of parameters (Spectra 1.1, 2506.23025); the best optimizer in full precision is not necessarily the best under quantization-aware training (2509.23500, up to 1.5B parameters). No study was found that varies depth, or that compares Muon and AdamW, for the ternary penalty.
- **Scope reduction logged before the run:** the queue text proposed "a depth sweep plus two extra widths"; that is what is run (depths 2, 4, 8 at one width; widths 128 to 384 at one depth). No grid over width and depth jointly.

## 2. Methodology

### 2.1 Data and model
Tiny Shakespeare, character level, 90% / 5% / 5% contiguous split (as E000005, E000028 and E000029). GPT of E000029: heads 4, FFN 4·d, context 128, dropout 0.1; parameters of the hidden matrices about 0.4 M (d 128, 2 layers), 0.8 M (d 128, 4 layers), 1.6 M (d 128, 8 layers), 1.8 M (d 192), 3.2 M (d 256) and 7.1 M (d 384).

### 2.2 Training and tuning (fixed before the first run, `configs/search_space.yaml`)
Batch 64, 1 500 steps, 5% warm-up, cosine to 10%, bf16 autocast. **Per cell and arm:** 12 random-search trials with **independent random draws per arm** (generator seeded by `sampler_seed` and a hash of the arm name), each **as long as the final run (1 500 steps)**, tuning seed 1000, validation loss; the **3 best trials are re-run with tuning seeds 1001 and 1002**; the winner is the trial with the lowest mean validation loss over its three tuning seeds; then 10 final seeds (0–9) evaluated on the test split. Tuned hyperparameters: AdamW arms lr, weight decay, β2 (3); Muon arms lr, weight decay, aux_lr (3): the same number per arm. Ranges as in E000029.

### 2.3 Metrics
**Primary:** the slope difference S_muon − S_adamw defined above, from test loss in nats per character. **Secondary:** the depth effect D_opt per optimizer. **Divergence:** a run is diverged if its loss is not finite (it then counts as loss 10.0 and is reported per arm); no run is dropped.

### 2.4 Statistics
Percentile bootstrap (10 000 resamples of the 10 seeds inside each of the 24 cells; penalties, slopes and differences recomputed per resample) for all intervals; Holm over the 2 depth tests. Four widths give a trend over this range, not a scaling law.

### 2.5 Borrowed material
The final-run results of E000029 (160 runs, same code, data and seeds, 750-step tuning with shared draws) are kept in `results/borrowed/` only for the protocol check; no confirmatory comparison uses them.

### 2.6 Reproduce
```bash
cd experiments/E000061-ternary-muon-width-depth
uv sync --frozen && bash scripts/reproduce.sh
```
Downloads Tiny Shakespeare (about 1.1 MB) on first use.

### 2.7 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12 (managed); torch as in `uv.lock`. Not bit-deterministic. Some runs may share the GPU with other experiments; seconds per run are therefore only indicative.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`), following the pre-registered plan. The run was not interrupted and no arm diverged (0 of 240 final runs, 0 of 288 tuning trials at seed 1000).

### 3.1 Penalty per cell

Penalty = mean test loss of the ternary arm minus that of the full-precision arm with the same optimizer, width and depth (nats/char); 95% bootstrap CI over the 10 seeds.

| Width | Layers | Optimizer | fp loss | ternary loss | penalty (95% CI) | penalty / fp loss | seconds fp / tern |
|---|---|---|---|---|---|---|---|
| 128 | 4 | adamw | 1.6334 | 1.7150 | +0.0815 [+0.0716, +0.0923] | +5.0% | 28 / 32 |
| 128 | 4 | muon | 1.5904 | 1.6733 | +0.0829 [+0.0760, +0.0896] | +5.2% | 70 / 79 |
| 192 | 4 | adamw | 1.6175 | 1.6409 | +0.0233 [+0.0122, +0.0350] | +1.4% | 30 / 40 |
| 192 | 4 | muon | 1.5675 | 1.6148 | +0.0473 [+0.0385, +0.0564] | +3.0% | 72 / 78 |
| 256 | 4 | adamw | 1.5768 | 1.6193 | +0.0425 [+0.0312, +0.0528] | +2.7% | 43 / 42 |
| 256 | 4 | muon | 1.5643 | 1.5871 | +0.0228 [+0.0151, +0.0307] | +1.5% | 79 / 91 |
| 384 | 4 | adamw | 1.5697 | 1.5743 | +0.0046 [-0.0032, +0.0121] | +0.3% | 108 / 80 |
| 384 | 4 | muon | 1.5593 | 1.5807 | +0.0214 [+0.0128, +0.0313] | +1.4% | 149 / 132 |
| 128 | 2 | adamw | 1.6659 | 1.7882 | +0.1222 [+0.1125, +0.1324] | +7.3% | 14 / 17 |
| 128 | 2 | muon | 1.6322 | 1.7579 | +0.1256 [+0.1154, +0.1352] | +7.7% | 34 / 29 |
| 128 | 8 | adamw | 1.5963 | 1.6668 | +0.0705 [+0.0595, +0.0815] | +4.4% | 42 / 57 |
| 128 | 8 | muon | 1.5392 | 1.6094 | +0.0702 [+0.0627, +0.0780] | +4.6% | 122 / 119 |

### 3.2 Primary and secondary tests

**Primary (H1).** S_adamw = -0.0425 [-0.0507, -0.0348], S_muon = -0.0401 [-0.0470, -0.0329] nats/char per doubling; difference +0.0024 (95% bootstrap CI [-0.0083, +0.0136]); H1 (difference < 0, CI upper limit below 0): **not supported**.

**Secondary (Holm over 2): depth effect at d = 128, penalty(8 layers) − penalty(2 layers).**

| Optimizer | difference (95% CI) | two-sided bootstrap p | p (Holm) | differs |
|---|---|---|---|---|
| adamw | -0.0517 [-0.0666, -0.0372] | 0.0000 | 0.0000 | yes |
| muon | -0.0554 [-0.0677, -0.0426] | 0.0000 | 0.0000 | yes |

**Reading.** H1 is not supported: the penalty slopes are almost the same (−0.0425 under AdamW, −0.0401 under Muon per doubling), and the CI of their difference spans zero. The depth effect is clear for both optimizers.

### 3.3 Exploratory (uncorrected) and unexpected findings

Penalty under Muon minus penalty under AdamW, per cell:

| Width | Layers | difference (95% bootstrap CI) |
|---|---|---|
| 128 | 4 | +0.0013 [-0.0113, +0.0137] |
| 192 | 4 | +0.0239 [+0.0093, +0.0381] |
| 256 | 4 | -0.0197 [-0.0325, -0.0059] |
| 384 | 4 | +0.0168 [+0.0050, +0.0294] |
| 128 | 2 | +0.0034 [-0.0108, +0.0173] |
| 128 | 8 | -0.0003 [-0.0134, +0.0134] |

Protocol check, this experiment (12 trials as long as the final run, 3 tuning seeds) minus E000029 (borrowed final files, other tuning protocol):

| Cell | this | E000029 | difference (CI) |
|---|---|---|---|
| fp_adamw_d128 | 1.6334 | 1.6266 | +0.0068 [-0.0022, +0.0153] |
| tern_adamw_d128 | 1.7150 | 1.7445 | -0.0295 [-0.0385, -0.0196] |
| fp_muon_d128 | 1.5904 | 1.5682 | +0.0222 [+0.0147, +0.0308] |
| tern_muon_d128 | 1.6733 | 1.6705 | +0.0027 [-0.0052, +0.0109] |
| fp_adamw_d256 | 1.5768 | 1.5750 | +0.0017 [-0.0067, +0.0108] |
| tern_adamw_d256 | 1.6193 | 1.6108 | +0.0084 [-0.0016, +0.0180] |
| fp_muon_d256 | 1.5643 | 1.5738 | -0.0095 [-0.0163, -0.0028] |
| tern_muon_d256 | 1.5871 | 1.5825 | +0.0046 [-0.0047, +0.0141] |

Diverged final runs: 0. Diverged tuning trials (seed 1000): 0.

- The penalty is not monotone in width inside single cells: under AdamW it is 0.023 at d = 192 and 0.043 at d = 256; under Muon 0.047 at d = 192 and 0.023 at d = 256. The per-cell Muon-minus-AdamW differences change sign (−0.020 to +0.024), which points to tuning noise of a 12-trial search, not to an optimizer effect.
- The full-precision Muon arm beats the full-precision AdamW arm in every cell (for example 1.5904 against 1.6334 at d = 128); at d = 384 the two are close (1.5593 against 1.5697), as in E000029.
- In all 8 cells compared with E000029 the mean loss changes by less than 0.03 nats/char; the largest change is the ternary AdamW arm at d = 128, 0.0295 lower than in E000029 (CI [−0.039, −0.020]), a tuning-protocol effect on one arm.

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** The 10 seeds vary initialization and the order of the random training windows on one fixed text and one fixed contiguous train/validation/test split, so the intervals describe initialization and mini-batch variance only, not variation between texts.
- **Tuning.** 12 trials per arm with independent draws, tuning as long as the final run, 3 tuning seeds for the best candidates (the winner is chosen by the mean over its three tuning seeds); a 12-trial random search is a noisy optimum, and both optimizers tune the same number of hyperparameters (3). The cells (128, 4) and (256, 4) repeat E000029 cells with a different protocol: differences between them show how much the verdicts depend on the tuning protocol.
- **Compute.** Equal steps (1 500) and batch size for all arms; ternary arms are 2–3× slower per step in this implementation; no compute matching is claimed.
- **Fixed settings.** Context 128, dropout 0.1, 4 heads, FFN ratio 4, warm-up 5% and the absmean quantizer are fixed, not tuned; learning-rate ranges are the same for all widths, so an optimum at the range edge is checked in the best configurations.
- **Power.** The penalty is a difference of two losses; at d = 384 it may be near zero, and the full-precision loss may saturate (as for Muon at d = 256 in E000029), in which case the slope reflects data and step limits, not width.
- **Multiple comparisons.** One primary test; Holm over the 2 depth tests; everything else is exploratory and uncorrected.
- **Pre-registration.** Plan committed and pushed before the first tuning run; hash in `experiment.yaml`.
- **Scope.** One text (Tiny Shakespeare), character level, 1 500 steps, models up to 7 M hidden parameters, widths 128 to 384 at 4 layers and depths 2 to 8 at d = 128; no grid over both, no tokenized text, no billion-parameter models.
- **Results-time caveats.** The primary null is not an equivalence: no margin was pre-registered, and the CI of the slope difference ([−0.0083, +0.0136]) is wide relative to the slopes themselves. The penalty is a difference of two noisy means and is not monotone in width in single cells; 1 500 steps at a loss still falling means that larger widths may be undertrained relative to smaller ones.

### 3.5 Findings registered
- **F-125 (null):** the ternary-penalty slope per doubling of width is the same under Muon (−0.0401) and AdamW (−0.0425); difference +0.0024, CI [−0.0083, +0.0136]; H1 not supported, equivalence not shown.
- **F-126 (positive):** the ternary penalty shrinks with width under both optimizers (5.0% to 0.3% under AdamW, 5.2% to 1.4% under Muon).
- **F-127 (positive):** the ternary penalty falls with depth at d = 128 (−0.052 and −0.055 nats/char from 2 to 8 layers, Holm p < 0.0001).

## 4. Paper draft

**Abstract.** Ternary (absmean, straight-through) hidden weights cost loss in small transformers, and it is unclear whether Muon changes how that cost scales. On Tiny Shakespeare with 24 arms (ternary or full precision, Muon or AdamW, widths 128 to 384 at 4 layers and depths 2 to 8 at d = 128), each tuned with 12 independent trials as long as the final run and the best 3 confirmed on two more tuning seeds, 10 seeds per cell, we pre-registered that the penalty slope per doubling of width would be steeper under Muon. It is not: -0.0401 under Muon and -0.0425 under AdamW nats/char per doubling, difference +0.0024 (95% bootstrap CI [-0.0083, +0.0136]). Both optimizers show the penalty falling with width (5.0% to 0.3% under AdamW, 5.2% to 1.4% under Muon) and with depth (2 to 8 layers: -0.052 and -0.055 nats/char, Holm p < 0.0001). The cell-level penalty is not monotone, so the result is a trend, not a law.

**Discussion.** The pre-registered idea was that the orthogonalizing optimizer would let ternary hidden layers catch up with full precision faster as models grow. In this small setting it does not: both optimizers close the gap at the same rate with width, and both close it with depth. The loss cost of ternary hidden layers is about 5% at d = 128 with 4 layers and falls to about 0.3-1.4% at d = 384; the depth effect is similar in size (7.5% at 2 layers, 4.5% at 8). The result matches the ternary scaling literature qualitatively (2411.05882 reports that small ternary models need roughly twice the hidden size), but the experiment measures one text at character level for 1 500 steps and cannot say whether the trend holds for tokenized text or billion-parameter models. Cell-level differences between optimizers change sign and are of the size of the tuning noise.

**Conclusion.** For small character-level transformers, the ternary penalty falls with width and depth and Muon does not change the rate; use width or depth, not the optimizer, to shrink it.

## 5. Relevance score

Both dates: 2026-12-25. Scored from scratch for this experiment against the rubric anchors (N: "combination not found in a documented literature search" = 3, incremental extension scored below it; A: "no measurable practical gain" = 0, narrow setting = 1). Hand computation: 0.25·2.0 + 0.25·2.5 + 0.15·3.0 + 0.10·1.25 + 0.15·1.0 + 0.10·4.0 = 0.500 + 0.625 + 0.450 + 0.125 + 0.150 + 0.400 = 2.250. ERS = **2.25** (N 2.0, E 2.5, R 3.0, TRL 3 -> T 1.25, A 1.0, C 4.0).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 2.0 | Ternary scaling (2411.05882, Spectra 2506.23025) and optimizers under quantization-aware training (2509.23500) are studied; the two 2026-12-24 searches (snippet-level) found no comparison of how the ternary penalty shrinks with width and depth under Muon against AdamW: a small-scale extension of our own E000029 with a known optimizer. |
| E evidence | 2.5 | 10 seeds per cell, 24 arms with independent 12-trial tuning draws and 3 tuning seeds; the primary slope difference is +0.0024 nats/char per doubling (CI [-0.0083, +0.0136]), so H1 is not supported and no equivalence was pre-registered; the depth effects (-0.052 and -0.055, Holm p < 0.0001) and the negative width slopes (-0.043, -0.040) are clear descriptive trends on one text; scored 2.5 because the pre-registered test is inconclusive and the penalty is non-monotone in single cells (AdamW d = 192: 0.023, d = 256: 0.043). |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first tuning run (commit b62aff1); one-command script; the text downloads automatically; 16.7 h of summed run time (6.6 h wall) on one consumer GPU, run once without interruption; protocol check against E000029 within 0.03 nats/char in all 8 borrowed cells; no clean-clone run and no third-party reproduction. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory measurement on a 0.84-7 M-parameter character model; no application. |
| A applicability | 1.0 | Practical gain: none; the result is a planning number (the loss cost of ternary hidden layers falls with width and depth for both optimizers) and a negative on Muon as a way to shrink it, with no usable improvement for any task. |
| C timeliness | 4.0 | Ternary (BitNet-style) language models and Muon are both active 2025-2026 topics with many papers in the searches; our scale is small. |

Search queries: "ternary weight LLM scaling gap to full precision shrinks with model size depth width optimizer Muon"; "BitNet b1.58 scaling laws ternary quantization-aware training loss penalty width depth".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-25: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000029 | 2.0 | 3.5 | 2.5 | 3 | 1.25 | 2.0 | 4.0 | 2.58 |
| E000030 | 1.5 | 4.0 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.40 |
| E000042 | 2.0 | 2.5 | 3.0 | 3 | 1.25 | 1.0 | 3.5 | 2.20 |
| E000052 | 1.0 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.15 |
| E000057 | 2.0 | 4.0 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.60 |
| **E000061 (this)** | 2.0 | 2.5 | 3.0 | 3 | 1.25 | 1.0 | 4.0 | 2.25 |

- WARN: R: sentence identical to E000042: "no clean-clone run and no third-party reproduction...."

<!-- END:ers-validation -->

## 6. References
1. Nielsen, Schneider-Kamp. When are 1.58 bits enough? A Bottom-up Exploration of BitNet Quantization (arXiv:2411.05882).
2. Spectra 1.1: Scaling Laws and Efficient Inference for Ternary Language Models (arXiv:2506.23025).
3. Optimizers under quantization-aware training (arXiv:2509.23500).
4. E000029 (this repository), parent.
