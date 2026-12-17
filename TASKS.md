# Team Swift — Task Tracker

**Project:** Training on the labels it will really see — measured segmentation errors for long-term action anticipation
**Team:** Fozil (230336) · Hikmatillo (230272) · Abdikarim (230544)
**Lecturer:** Ibragim Atadjanov

## How to use this file

- Tick a task by changing `- [ ]` to `- [x]` once its "done when" condition is met. Add the date at the end, e.g. `(14 Nov)`.
- Update your section before each weekly meeting.
- Unmarked tasks are **must-have**. *(should)* and *(nice)* tasks are the first to cut if we fall behind.
- Record every scope or method decision in the [Decisions log](#decisions-log) at the bottom.

**Current milestone — team review for course submission (8 December 2026).** The official study finished on 29 November. All five methods have results for both observation sources across four Breakfast splits and five 50Salads splits, using five seeds and eight forecast settings. The final runner verified all 3,600 scores against their forecast archives. [Verified results](results/final/analysis/summary.md) · [Research report](results/final/release/REPORT.md)

### Submission and sign-off

- [x] Prepared the five-page paper, its editable source, seven presentation slides with speaker notes, and the code and results package (8 Dec). [Paper](submission/paper.pdf) · [Word](submission/paper.docx) · [Slides](submission/presentation.pptx) · [Slide PDF](submission/presentation.pdf) · [Complete review package](submission/Team-Swift-review.zip)
- [x] Reconciled all nine official and nested tuning partitions, both test prefix exports, both training history exports and the 3,600-row grid with the saved artifacts (8 Dec).
- [x] All 51 tests passed from the extracted review copy using a fresh plotting cache. Checked the paper table against all 20 official mean and seed-SD pairs and verified the nested archive (8 Dec).
- [ ] Fozil reviews the dataset description, segmentation at each observation cut and upstream attributions. Independently review Hikmatillo’s anticipator. [Folds](segmentation/folds.py) · [Forecast model](anticipation/model.py)
- [ ] Abdikarim reviews the four paired intervals, the six main calibration misses and the stronger in-sample Breakfast result. Independently review Fozil’s data and segmentation code. [Intervals](results/final/analysis/50salads-paired-comparisons.md) · [Calibration](results/final/analysis/calibration.csv)
- [ ] Hikmatillo reviews the assembled paper and Abdikarim’s evaluation code. Check the scoring windows, class weighting and fixed-seed interpretation. [Metric](anticipation/protocol.py) · [Subject bootstrap](analysis/compare.py)
- [ ] Team confirms author names and order, citations and assistance disclosure, lecturer requirements for format, project categories and feature use, and approval for submission. Record the reviewer and date when each signs off.
- [ ] Hikmatillo submits the approved version through the course channel and records its receipt. The paper uses an A4 research format pending a lecturer template. [Local example for the presentation](results/final/analysis/breakfast-demo.svg)

### Attribution review (8 December)

The Breakfast lab card lists CC BY 4.0. The University of Dundee lists CC BY-NC-SA 4.0 for 50Salads. OpenAIRE indexes the Zenodo feature release as CC BY. The team’s earlier notes specify version 4.0 for the features; the direct deposit’s version still needs confirmation before redistributing those files. The supporting package contains code and aggregate results, with dataset citations and links. [Breakfast](https://huggingface.co/datasets/Serrelab/breakfast-actions#links-and-license) · [50Salads](https://discovery.dundee.ac.uk/en/datasets/50-salads/) · [Zenodo feature deposit](https://doi.org/10.5281/zenodo.3625992) · [Indexed feature record](https://explore.openaire.eu/search/dataset?pid=10.5281%2Fzenodo.3625992)

Both upstream implementations include MIT terms and the Commons Clause. The reviewed copy of `study.zip` inside the submission package includes both upstream notices verbatim, an attribution file and a test-only correction that isolates the release test from font discovery. All training and scoring code and all archived reference results match the original local study ZIP. [MS-TCN license](https://github.com/yabufarha/ms-tcn/blob/master/LICENSE) · [Original anticipator license](https://github.com/yabufarha/anticipating-activities/blob/master/LICENSE)

### Earlier milestone notes

On 19 November the 50Salads split 1 tuning run started with seed 0 on CPU. The
B0 candidates completed GT-observation validation on the 10 held-out videos
(23.21% mean MoC at 10 epochs and 28.77% at 20 epochs). Predicted-input validation selected
10 epochs (14.31% vs 11.98%). All four tuning fold segmenters finished. The 5,745 distinct
prefixes cover all 30 tuning-training videos. One prefix per fold was reproduced frame for
frame and all archives passed shape, class and coverage checks. The official 50Salads split 1
pilot has finished with the settings in `results/benchmark/selections/50salads/split1.json`.
All 1,712 Breakfast features are verified. The split 1 tuning segmenter reached 14.22%
frame accuracy on 20% prefixes and 19.38% on 30% prefixes at epoch 7, across 374 videos
from ten held-out subjects. The 10-epoch B0 anticipator scored 54.80% with clean observations
and 5.03% with the epoch-7 observations. [Checkpoint validation](results/diagnostics/breakfast/split1/tuning/segmenter-epoch-7/report.json)
and [held-out anticipation scores](results/diagnostics/breakfast/split1/tuning/segmenter-epoch-7/B0_e10-observation-gap.json).

Breakfast split 1 tuning finished on 24 November. The 20-epoch model with a 50% chance
of using out-of-fold observations scored 7.85% on predicted labels. B0 scored 5.48%,
B1 scored 6.83% and B2 scored 7.43%. Simulated training errors exceeded the measured
frame-error rate by 10.0 points. The official five-seed comparison started on 24 November.
[Selected settings](results/benchmark/selections/breakfast/split1.json) and
[official training log](results/replication/logs/breakfast-main.log).

The separate clean-label B0 baseline completed all four official Breakfast splits
at five seeds, averaging 47.50% with a seed standard deviation of 0.78 points.
[Reproduction results](results/analysis/summary.md)

**Software update (15 Nov):** isolated inner tuning folds, B1 segment-corruption calibration,
B2 smoothing, sequential multi-split/multi-seed orchestration, configuration/provenance checks,
epoch recovery, idempotent CSVs, bootstrap comparisons, reports, failure CSVs and SVG timelines
are implemented. The complete synthetic workflow passes. The week-6 gate below records the
first official comparison. Cross-split replication and research approvals remain open.
See `experiments/PROTOCOL.md`. This implementation note is not a preregistration claim.

---

## Calendar

| Week | Dates | Focus | Lead |
|---|---|---|---|
| 0 | | Finalise proposal, get approvals | All |
| 1–2 | | Foundations: data, folds, evaluation, anticipator skeleton | Fozil |
| 3–4 | | Reproduce B0, measure the gap (**go/no-go**) | Hikmatillo |
| 5–6 | | First full comparison on split 1 | Hikmatillo |
| 7–8 | | All splits × 5 seeds, **code freeze** | Hikmatillo |
| 9–11 | | Ablations, stress tests, analysis, **results freeze** | Abdikarim |
| 12–13 | | Report, code release, demo | Hikmatillo |

---

## Gates (decision points)

| Week | Check | Result | Decision |
|---|---|---|---|
| 3 | MS-TCN pilot: time per run on 50Salads split 1 | **10.1 min/run** (50 epochs, RTX 3050 Laptop, 13 Nov). Breakfast has ~13× the frames per epoch: estimate ~2.2 h per run, ~9 h per split, ~40 GPU-h for all 45 runs | Full plan looks feasible on this laptop; confirm with the first Breakfast run, else R2 fallback (50Salads + Breakfast split 1, K = 2) |
| 3 | Does the released code of [1] run? | No — needs Python 2.7 + TF 1.x. Our port matches it exactly in `tests/test_reference.py`; B0 with GT, Breakfast 4 splits, 1 seed: mean of 8 = **46.8** vs 49.4 in [1] (α=0.3 within 1.5 points, α=0.2 2.5–5 lower) | R3 fallback: use our port; run 5 seeds to see if the α=0.2 difference is seed noise |
| 4 | GT-vs-predicted gap (B0, MS-TCN observations) | 50Salads split 1 (1 seed, 10 test videos): mean of 8 **20.3 → 16.5**; α=0.2, β=0.1: **45.7 → 32.9**. Breakfast split 1 segmenter tuning is underway (threshold: ___). | Proceed / R1 fallback (low-label segmenter) |
| 6 | First comparison of proposed, B0 and B1 | 50Salads split 1 with predicted observations. The proposed gain over B0 was +4.55 points for seed 0 and +0.67 across seeds 0–4 (paired 95% subject interval −4.56 to +4.93). | The gain changes sign across training seeds. Evaluate other official splits to assess generalisation. |
| 8 | Code freeze — no new method variants after this | | |
| 11 | Results freeze | Verified analysis and release artifacts recorded on 29 Nov. | Team sign-off pending. |

---

## Team (shared)

### Week 0 — Finalise proposal
- [ ] Revise proposal to v1.0:
  - [ ] Define B1 as segment-level corruption (boundary shifts, class swaps, splits), matched on frame error **and** segment count
  - [ ] Add B2: smoothed MS-TCN output (merge short segments / median filter)
  - [ ] Replace "non-overlapping intervals" with a paired bootstrap on the difference; define "holds on 50Salads"
  - [ ] State how p and epochs are chosen (tuning fold only)
  - [ ] State the MS-TCN truncation regime (how the segmenter handles the cut-off at α)
  - [ ] Write β as {0.1, 0.2, 0.3, 0.5}; write the gap-recovered formula with explicit terms
  - [ ] Cite stacking (Wolpert 1992) and jackknife training; reframe contribution (ii)
  - [ ] Fix the milestone/ownership mismatch in section 08
  - [ ] Tick the "Before submission" checklist
- [ ] Lecturer confirms Category C primary / G secondary
- [ ] Lecturer confirms that precomputed video features count as computer vision
- [x] Completed training on the local NVIDIA GeForce RTX 3050 Laptop GPU (29 Nov).
- [ ] Fill in the calendar dates above

### Setup
- [ ] Git repo created; all three can push
- [ ] Results CSV format agreed: `dataset, split, method, obs_source, eval_set, seed, alpha, beta, moc` (written by `anticipation/evaluate.py`)
- [ ] Weekly meeting slot fixed: ___
- Original timing requirement unmet. Baseline and pilot test runs preceded the final protocol. The dated analysis plan and this chronology are recorded in [the protocol](experiments/PROTOCOL.md).

---

## Fozil — Data & segmentation

### Weeks 1–2 — Data and folds
- [x] Download Zenodo 3625992 (I3D features + labels). The full archive matched the published MD5 and all 1,712 Breakfast features passed frame alignment checks (19 Nov). [Transfer and verification log](results/validation/breakfast-download.log)
- [x] Verify counts: Breakfast 1,712 videos / 48 classes / 4 splits; 50Salads 50 videos / 5 splits — `python -m segmentation.verify` (Breakfast checked again with all features on 19 Nov).
- [x] Check 50Salads class mapping (MS-TCN release vs [1]) and record the choice in the decisions log (13 Nov)
- [ ] Team signs off on the attribution review above before external distribution. The review package includes the two upstream code notices (8 Dec).
- [x] Build K = 4 subject-disjoint folds inside each training split, plus a tuning hold-out — outer fold 0; `segmentation.folds` also writes inner folds excluding all tuning subjects (15 Nov)
- [x] Leakage test passes: no subject appears in two folds or in both train and test — checked when folds are written, plus `tests/test_segmentation.py` (13 Nov)

### Weeks 3–4 — Segmenters
- [x] MS-TCN pilot on 50Salads split 1; record the time per run in the Gates table — 10.1 min; test Acc 76.7 / Edit 65.1, in-sample Acc 98.4 (13 Nov)
- [x] Decide and document the truncation regime — main runner defaults to prefix-only `oof_cuts`; `full` retained as an ablation (15 Nov, implementation default)
- [x] Full split and four fold segmenter checkpoints present on all nine official splits (verified 8 Dec).
- [x] Both test-prefix directories (20% and 30%) cover every official test video in every split (verified 8 Dec).
- [x] Fold (out-of-fold) segmenters started on the isolated 50Salads split 1 tuning folds (19 Nov)

### Weeks 5–6 — Error data
- [x] Out-of-fold archives cover every official training video in all nine splits (verified 8 Dec). [Detailed split 1 spot-check](results/validation/50salads-split1-main-oof.json)
- [x] In-sample archives cover the same training videos in all nine splits (verified 8 Dec). [Detailed split 1 spot-check](results/validation/50salads-split1-main-in-sample.json)
- [x] Training and test observation error reports and figures are present for all nine main splits (verified 8 Dec). [Calibration summary](results/final/analysis/calibration.csv)
- [x] Segment-level corruption generator for B1. The 50Salads split 1 tuning profile met both tolerances on all 5,745 cuts. Frame error was 24.68% measured and 25.96% simulated. Predicted-to-GT segment ratios were 1.377 and 1.411, respectively (19 Nov).
- [x] Smoothed test observations evaluated across all nine official splits (29 Nov). [Final results](results/final/analysis/summary.md)
- [ ] *(should)* Several checkpoints per fold saved, to build the error bank

### Weeks 7–11 — Ablation and stress-test inputs
- [x] *(should)* Boundary-only and class-only generators implemented and calibrated on all 5,745 training prefixes of the 50Salads split 1 validation pilot (19 Nov).
- [x] *(should)* Single-stage TCN prefix outputs generated for the 50Salads split 1 validation pilot (19 Nov). The model trained on the same 30 videos for 50 epochs. All 20 prefixes for each segmenter matched a fresh replay.
- [ ] Low-label segmenter (trained on 25% of videos) — **only if the week-4 gate triggers R1**

### Weeks 12–13 — Report
- [x] Data and segmentation sections drafted in the submission paper (8 Dec). [Paper](submission/paper.pdf)
- [x] Data acquisition, feature verification and split preparation documented (verified 8 Dec). [README](README.md) · [Reproduction instructions](experiments/REPRODUCE.md)

### Review
- [ ] Reviewed the anticipator code (Hikmatillo)

---

## Hikmatillo — Anticipator

### Weeks 1–2 — Implementation
- [ ] Try running the released code of [1]; record the result in the Gates table — needs Python 2.7 + TF 1.x; read instead, and `tests/test_reference.py` checks our port against it
- [x] PyTorch reimplementation of the RNN anticipator from [1] — `anticipation/` (13 Nov)
- [x] Data loader with a switchable label source (`--train-source gt | full:DIR | prefix:DIR`) (13 Nov)
- [x] p-mixing inside the data loader (predicted labels with probability p, GT otherwise) (13 Nov)
- [x] Fixed seeds; config saved with every run; results appended to the shared CSV (13 Nov)

### Weeks 3–4 — Reproduce B0
- [ ] B0 with GT observations matches [1] within ~1–2 points (60.4 MoC at α=0.2, β=0.1, Breakfast). The five-seed reproduction scored 57.23% on that window. [Horizon comparison](results/analysis/reference-comparison.md)
- [x] The B0 clean-minus-predicted observation gaps averaged 40.89 points on Breakfast and 5.45 points on 50Salads (29 Nov). [Gap table](results/final/analysis/observation-gap.md)
- [ ] Week-4 go/no-go decision recorded

### Weeks 5–6 — First comparison (split 1, 1–2 seeds)
- [x] B1 trained and evaluated on official 50Salads split 1, seed 0 (19 Nov). Its synthetic training errors met both calibration tolerances on the 7,495 cuts.
- [x] Proposed method trained and evaluated on the same official split and training seed (19 Nov).
- [x] B2 evaluated on the official 50Salads split 1 test videos (seed 0, 19 Nov). B2 scored 11.00% with smoothed inputs and B0 scored 12.42% with the original predictions. See `results/benchmark/analysis/50salads-B2-vs-B0-mstcn.json`.
- [x] Pilot p chosen on the 50Salads split 1 tuning fold and recorded in the decisions log (19 Nov).
- [x] First comparison table ready for the week-6 gate (19 Nov). [Scores and paired intervals](results/benchmark/analysis/50salads-paired-comparisons.md)

### Weeks 7–8 — Scale up
- [x] Run scripts for all splits × 5 seeds × 8 (α, β) settings — `experiments.run`, tuning then main; synthetic integration verified (15 Nov)
- [x] All five methods completed all nine splits and five seeds (29 Nov). [Official scores](results/final/analysis/results.csv)
- [ ] Code freeze (end of week 8)
- [x] Method section drafted in [the experiment protocol](experiments/PROTOCOL.md), covering input features, segmentation, training examples, recursive forecasting, selection and uncertainty (19 Nov).

### Weeks 9–11 — Ablations
- [x] In-sample vs out-of-fold training compared in the 50Salads split 1 pilot (19 Nov). Out-of-fold training gained 3.09 points on predicted observations, with a paired interval of −2.32 to +7.74.
- [x] *(should)* Boundary-only vs class-only errors evaluated on 50Salads split 1 validation, seed 0 (19 Nov). Predicted-input MoC was 11.13% and 11.40%, respectively. The paired 95% interval for class minus boundary was −5.37 to +5.90 points. [Validation summary](results/diagnostics/50salads/split1/tuning/corruption/seed0/summary.json)
- [ ] *(should)* p ∈ {0.5, 1}
- [x] Each model was evaluated with predicted and clean inputs. The lower paired bounds for the proposed-minus-B0 clean-input effects exceeded the −1 point margin on both datasets (29 Nov). [Report](results/final/release/REPORT.md)
- [ ] *(nice)* CNN anticipator from [1]

### Weeks 12–13 — Report and release (lead)
- [x] Submission manuscript assembled from the verified methods and results for team review (8 Dec). [Editable draft](submission/paper.docx)
- [x] Full queue and table reproduction commands documented (verified 8 Dec). [Reproduction guide](experiments/REPRODUCE.md) · [README](README.md)
- [ ] Team authorizes external distribution of the reviewed code and results package.

### Review
- [ ] Reviewed the evaluation code (Abdikarim)

---

## Abdikarim — Evaluation & analysis

### Weeks 1–2 — Shared evaluation
- [x] Shared truncation module: (α, β) → observed and target frames — `anticipation.protocol` (verified 15 Nov)
- [x] MoC accuracy evaluation — pooled per-class counts; reference-transcription tests (verified 15 Nov)
- [x] Unit tests on small hand-made sequences — `tests/` (15 Nov)
- [x] Evaluation cross-checked against Python 3 transcriptions of [1]; this does not establish TensorFlow/PyTorch training equivalence (15 Nov)

### Weeks 3–4 — Analysis tools
- [x] Gap table generated for available paired B0 results. See `results/analysis/observation-gap.md` and the per-window CSV (19 Nov). The interim Breakfast tuning result is recorded separately in the [epoch-7 observation gap](results/diagnostics/breakfast/split1/tuning/segmenter-epoch-7/B0_e10-observation-gap.json).
- [x] Paired bootstrap — `analysis.compare`; paired subject clusters by default, optional video units; conditional on training seeds (15 Nov)
- [x] Script: results CSV → tables — `analysis.report`, excludes tuning/custom bundles (15 Nov)

### Weeks 5–8 — Reference and metrics
- [x] Gap recovery measured for the official 50Salads split 1 pilot (19 Nov). The proposed gain of 4.55 points divided by B0's clean-to-predicted gap of 3.29 gives 1.38. The ratio can exceed one when the proposed model also improves on clean inputs.
- [x] Error-statistics plots implemented for frame error, edit score, segment count ratio and final-frame error. The 50Salads split 1 official-prefix figure is in `results/analysis/50salads-B0-observation-errors.svg` (19 Nov). The out-of-fold comparison follows training.
- [x] Collected the published FUTR numbers for both datasets (19 Nov). The training host could not fetch the authors’ code. Table 1 supplies all eight windows per dataset. [FUTR paper](https://openaccess.thecvf.com/content/CVPR2022/papers/Gong_Future_Transformer_for_Long-Term_Action_Anticipation_CVPR_2022_paper.pdf)

### Weeks 9–11 — Analysis (lead)
- [x] *(should)* Cross-segmenter stress test evaluated on the 50Salads split 1 validation holdout, seed 0 (19 Nov). Substituting single-stage observations changed B0, mixed B1 and proposed mean MoC by +0.20, +1.22 and −0.02 points. All three subject-paired intervals include zero. [Stress-test results](results/diagnostics/50salads/split1/tuning/segmenter-stress.json)
- [x] FUTR reference rows generated in `results/analysis/reference-comparison.md` with source links, input types and split coverage (19 Nov).
- [x] *(should)* Examined the 50Salads split 1 seed-0 class errors (19 Nov). Placing cucumber into the bowl contributed +2.31 points to the proposed model's gain over B0, while cutting lettuce contributed −1.76. Contributions weight each class by its share in each window's MoC and average the eight windows. [B0 class scores](results/benchmark/analysis/50salads-split1-seed0/B0/per_class.csv) and [proposed class scores](results/benchmark/analysis/50salads-split1-seed0/proposed/per_class.csv).
- [x] The final runner produced the aggregate tables, subject-paired intervals, seed figures and local forecast examples from the saved scores and predictions (29 Nov). [Analysis manifest](results/final/analysis/manifest.json)
- [ ] Results freeze (end of week 11)

### Weeks 12–13 — Report and demo
- [x] Official scores, paired comparisons, calibration and limitations drafted for submission (8 Dec). [Paper](submission/paper.pdf)
- [x] *(nice)* Static timeline demo — `analysis.timeline`, multiple named prediction archives, SVG/PNG export (15 Nov)

### Review
- [ ] Reviewed the data and segmentation code (Fozil)

---

## If we fall behind — cut in this order

1. Running FUTR ourselves → quote published numbers
2. Interactive demo → static figure
3. Weaker-segmenter stress test
4. 50Salads seeds: 5 → 3
5. Boundary-only vs class-only ablation

**Never cut:** B0 / B1 / proposed on all Breakfast splits with 5 seeds and CIs, the in-sample vs out-of-fold ablation, 50Salads results, the report and code.

---

## Decisions log

| Date | Decision | Who | Why |
|---|---|---|---|
| 13 Nov | MoC = per-class accuracy pooled over all test videos, averaged over classes present in the scored GT frames | Hikmatillo | Matches `eval.py` of [1]; implemented in `anticipation/protocol.py` |
| 13 Nov | With more than 25 observed segments the anticipator keeps the last 25 | Hikmatillo | [1]'s prediction code feeds the first 25, which would inflate the gap for over-segmented MS-TCN outputs |
| 13 Nov | 50Salads: use the release's 19-class mapping (17 actions + `action_start`, `action_end`) | Fozil (proposed) | Same labels as the segmenter and as later anticipation work; [1] reports 17 classes, so its 50Salads numbers are not directly comparable |
| 13 Nov | Folds: K = 4 per training split, subjects balanced by video count, seed 0, tuning fold = fold 0 | Fozil (proposed) | Breakfast films each session with several cameras, so folds must split by subject |
| 13 Nov | 50Salads anticipator: `--len-scale 20` (Breakfast keeps [1]'s 6); now the default | Hikmatillo (proposed) | With 6, the length outputs collapse to zero on 50Salads (79% of training examples) and B0 falls below a copy-last-action baseline. Chosen on the tuning fold of split 1: mean MoC 25.4 vs 18.8 |
| 15 Nov | Main implementation uses prefix-only training cuts; whole-video training is an ablation | Code default | Aligns observed context with prefix-only test segmentation |
| 15 Nov | Tuning uses inner OOF segmenters trained without the outer tuning subjects | Implementation | Prevents indirect tuning leakage through training observations; increases compute beyond the original 45-model estimate |
| 15 Nov | Bootstrap subjects within each split; report seed SD separately | Code default | Preserves camera/session clustering; intervals are conditional on the trained seeds |
| 19 Nov | Use 10 epochs for all methods in the 50Salads split 1 seed-0 pilot | B0 validation | Predicted-observation validation averaged 14.31% at 10 epochs and 11.98% at 20 |
| 19 Nov | Pilot settings are p = 1 for proposed and in-sample, p = 0.5 for B1, and 30 frames for B2 smoothing | Isolated split 1 validation | Mean validation MoC on predicted observations was 16.02% for proposed, 13.63% for B1 and 16.21% for B2. In-sample inherits the proposed settings. |
| 19 Nov | Use the FUTR paper’s Table 1 for published reference scores | Analysis | The checkpoint README gives different numbers and labels the last horizon 0.4. The paper specifies 0.5, which matches this experiment. |
| 19 Nov | Preserve every segment in the isolated B1 timing and class controls | Split 1 validation diagnostics | Keeping the count fixed lets us vary timing or label identity independently and report the remaining segment-count mismatch explicitly. |
| | | | |
