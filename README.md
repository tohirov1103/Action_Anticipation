# Action Anticipation — Team Swift

Does training a label-based anticipator on measured segmentation errors close the gap between
ground-truth and predicted observations? See `Action_Anticipation_Proposal.pdf` and `TASKS.md`.

## Implementation status — 19 November 2026

The complete software workflow now includes isolated tuning, B0/B1/B2/proposed/in-sample runs,
checkpoint recovery, configuration checks, idempotent results, paired bootstrap comparisons,
error statistics, failure analysis and timeline figures. The original B0 runs cover four
Breakfast splits (seed 0, mean MoC 46.79) and 50Salads split 1 (seed 0, GT 20.27 vs
predicted observations 16.52). Synthetic smoke outputs serve as integration checks.

All 50Salads features are present. Split 1 benchmark tuning began on 19 November with seed 0.
On the 10-video validation holdout, B0 scored 23.21% mean MoC after 10 epochs and 28.77%
after 20 epochs with ground-truth inputs. With predicted observations it scored 14.31%
and 11.98%, respectively, selecting 10 epochs for the comparison.
All four tuning fold models finished. Their 30 held-out training videos produced 5,745
distinct prefixes. Archive coverage, subject isolation and one replay per fold are recorded in
`results/validation/50salads-split1-tuning-cuts.json`.
See `results/benchmark/tuning.csv` for scores and `results/benchmark/logs/` for progress.
On predicted validation observations, the selected proposed method scored 16.02% (p = 1),
B1 scored 13.63% (p = 0.5) and B2 scored 16.21% (30-frame threshold).

On the official split 1 test, mean MoC with predicted observations was 12.42% for B0,
15.20% for B1, 11.00% for B2, 13.88% for in-sample training and 16.97% for the proposed
out-of-fold method. The proposed gain was 4.55 points over B0 (paired 95% subject interval
−0.88 to +8.91) and 1.77 points over B1 (−5.94 to +7.80). With ground-truth observations,
the proposed model scored 21.53% and B0 scored 15.71%. These estimates use one training seed,
ten held-out videos and five subjects. [Official pilot comparison](results/benchmark/analysis/50salads-paired-comparisons.md)

All 7,495 distinct official training cuts passed checks on fold membership, prefix length
and class labels. One prefix per out-of-fold checkpoint matched a fresh replay. The
in-sample export used the same cuts and passed its own replay. The older full-training
segmenter records its training bundle path but lacks historical hashes of its training inputs.
[Out-of-fold verification](results/validation/50salads-split1-main-oof.json) and
[in-sample verification](results/validation/50salads-split1-main-in-sample.json).

The split 1 replication varies the anticipator seed while holding the seed-0 validation
selection, fold segmenters and prefix labels fixed. Use a separate output root to retain the
original pilot and its paired intervals.

```bash
mkdir -p results/replication/selections/50salads
cp results/benchmark/selections/50salads/split1.json results/replication/selections/50salads/
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python -m experiments.run \
    --dataset 50salads --splits 1 --seeds 0 1 2 3 4 --phase main --device cpu \
    --runs-dir runs/replication --output results/replication
python -m analysis.seed_plot --comparison results/replication/analysis/50salads-proposed-vs-B0-mstcn.json \
    --out results/replication/analysis/50salads-proposed-vs-B0-seeds.svg
```

With predicted test observations, five training seeds averaged 15.95% for the proposed method,
15.27% for B0 and 15.51% for B1 on this split. The proposed minus B0 difference averaged +0.67
points (paired 95% subject interval −4.56 to +4.93). The gain ranged from −2.98 to +4.55
across seeds, with a sample standard deviation of 2.75 points. The five-seed comparison
leaves the direction of the effect unresolved. All 400 window scores were independently recomputed
from predictions, and all five seed-0 models reproduced their original weights and forecasts.
[Paired comparisons](results/replication/analysis/50salads-paired-comparisons.md),
[differences by training seed](results/replication/analysis/50salads-proposed-vs-B0-seeds.svg)
and [verification record](results/validation/50salads-split1-five-seeds.json).

All 1,712 Breakfast feature files are installed. The 30,210,005,282-byte archive matched
Zenodo's published MD5. Every feature array matched its ground-truth frame count, and all
four official splits passed validation. Split 1 tuning used 1,086 training
videos and 374 validation videos. [Release verification](results/validation/breakfast-release.json)
and [tuning log](results/benchmark/logs/breakfast-tuning.log).
On split 1 the epoch-7 tuning checkpoint labeled 748 validation prefixes from ten held-out
subjects. Frame accuracy was 14.22% with 20% of each video observed and 19.38% with 30%
observed. Replaying the frozen weights reproduced every exported frame label. The selection
protocol uses the scheduled 50-epoch segmenter.
[Checkpoint validation](results/diagnostics/breakfast/split1/tuning/segmenter-epoch-7/report.json)
and [observed-prefix errors](results/diagnostics/breakfast/split1/tuning/segmenter-epoch-7/observation-errors.svg).

On the same 374 validation videos, the 10-epoch B0 anticipator (seed 0) averaged 54.80%
mean-over-classes accuracy with ground-truth observations and 5.03% with the epoch-7 labels.
The clean-to-predicted gap across eight windows was 49.77 points (paired 95% subject
bootstrap interval 46.54 to 54.80). [Validation observation gap](results/diagnostics/breakfast/split1/tuning/segmenter-epoch-7/B0_e10-observation-gap.json)

The selected 20-epoch model used out-of-fold observations with probability 0.5.
On predicted validation labels it scored 7.85%, compared with 5.48% for the plain baseline
and 7.43% with smoothing. Simulated-error training scored 6.83%. Its simulated frame-error
rate was 54.8% against a measured 44.8%. The official split 1 run uses the saved tuning
settings and five training seeds. [Tuning selection](results/benchmark/selections/breakfast/split1.json)
and [official run log](results/replication/logs/breakfast-main.log).

The [cross-split queue](results/cross-split/logs/queue.log) waits for the official
five-seed Breakfast split 1 run to finish scoring and writing its reports. It then tunes
Breakfast splits 2–4 with seed 0, evaluates all five seeds on those splits, and repeats
that sequence for 50Salads splits 2–5. Models go to `runs/replication`. The tables under
`results/cross-split` cover the remaining splits. The split 1 tables are in `results/replication`.

### Running all research milestones

From the project root in the laptop's Ubuntu terminal, this command runs the full study
on the NVIDIA GPU and resumes from the latest saved training epoch.

```bash
OMP_NUM_THREADS=1 .venv/bin/python -u -m experiments.research --device cuda --take-over
```

The launcher checks GPU access before transferring a live CPU queue. It reuses completed
training and verified forecasts. Per-phase progress is recorded in `results/cross-split/logs/`.
Use `--device cpu` without `--take-over` for a CPU run. The final stage verifies all
3,600 official window scores from archived forecasts before
writing the combined tables, subject-paired intervals, seed plots and local timeline demos to
`results/final/analysis`. Finally it runs the tests and creates `results/final/release/REPORT.md`
and `results/final/release/study.zip` for team review. Completed analysis and release stages
carry input and output checksums. A failed stage stops its successors and logs the error.
The team handles sign-off and publication. [Reproduction guide](experiments/REPRODUCE.md)

The Breakfast B0 reproduction with ground-truth observations finished at five seeds.
On 19 November the four saved seed-0 models were re-evaluated on CPU. Across 32 split/window
scores the mean was 46.7928%, with a maximum difference of 0.0002 percentage points from the
recorded scores. The per-window replay is in `results/validation/breakfast-shared-horizon-replay.json`.
Seed 1 completed all four official splits at 48.53%, 43.71%, 50.15% and 52.76%, averaging
48.79%. Seed 2 averaged 47.20%. The first three seeds average 47.59% across all four
official splits, with a sample standard deviation of 1.05 points. All 96 split/window
scores were checked against saved forecasts. Across all five seeds the mean was 47.50%
and the sample standard deviation was 0.78 points. [Reproduction results](results/analysis/summary.md)

## Setup

Use Python 3.9+ on Linux/macOS. Create a project environment (select the appropriate PyTorch
build for your CPU/GPU host), then download and extract the MS-TCN release:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m experiments.download --datasets breakfast 50salads
python -m segmentation.verify --dataset breakfast --require-features
python -m segmentation.verify --dataset 50salads --require-features
```

Each dataset folder then has `mapping.txt`, `groundTruth/`, `splits/` and `features/`. The
anticipator reads labels only; the segmenters read features.

The downloader resumes a `.part` file or an unfinished ZIP at the requested archive path.
It checks an overlap with the saved bytes before appending. If the server ignores range requests,
it compares the full saved prefix. Extraction verifies each selected file against its ZIP CRC.
To use a complete archive already on disk, pass
`--archive PATH --extract-only`. The download plus extracted features requires substantially
more space than the extracted datasets alone. Dependency versions are saved in new run configs.

This workspace contains the verified release at `data/data.zip`. On a host with a partial
copy, the following commands resume it and verify the extracted Breakfast data.

```bash
.venv/bin/python -m experiments.download --datasets breakfast --archive data/data.zip
.venv/bin/python -m segmentation.verify --dataset breakfast --require-features
```

If only curl can reach Zenodo, the commands below resume the same archive and verify the
release's published checksum before extracting Breakfast. Use one downloader at a time.

```bash
curl -L --fail --continue-at - --output data/data.zip https://zenodo.org/api/records/3625992/files/data.zip/content &&
    echo '078aa08875747e6264b892ae6e0ac7be  data/data.zip' | md5sum --check - &&
    python -m experiments.download --archive data/data.zip --datasets breakfast --extract-only &&
    python -m segmentation.verify --dataset breakfast --require-features
```

## Complete experiments

To reproduce the original 20-epoch baseline using only ground-truth labels on all official
splits, run the command below. Each split saves epoch checkpoints. Results for a seed enter
`results/results.csv` together once all its splits finish. On this workspace the active run
logs to `results/reproduction/breakfast/training.log`.

```bash
python -m experiments.reproduce --dataset breakfast --seeds 1 2 3 4 --device cpu
```

Start with a CPU integration check, independent of real data:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m experiments.smoke --out smoke
```

The smoke command trains small models on synthetic I3D-shaped features, runs tuning and all five
methods, exports comparisons/failures and a timeline SVG. Results are under `smoke/results/`.

For benchmark experiments, finish tuning before opening the main test comparison:

```bash
# Inspect commands without training or writing files.
python -m experiments.run --dataset 50salads --splits 1 --phase tuning --dry-run

# Five seeds; grid: p={0.5,1}, epochs={10,20}, smoothing minimum={5,15,30} frames.
python -m experiments.run --dataset 50salads --splits 1 2 3 4 5 --phase tuning --device cuda
python -m experiments.run --dataset 50salads --splits 1 2 3 4 5 --phase main --device cuda
python -m experiments.run --dataset breakfast --splits 1 2 3 4 --phase tuning --device cuda
python -m experiments.run --dataset breakfast --splits 1 2 3 4 --phase main --device cuda
```

Use `--device cpu` on a CPU host. `--seeds 0` and `--splits 1` limit a pilot. Grid flags are
`--p-grid`, `--epoch-grid`, `--smooth-grid`; `--regime full` is the whole-video training ablation.
New benchmark runs are written under `runs/benchmark/` and `results/benchmark/`. Selections
are written to `results/benchmark/selections/<dataset>/split<k>.json` using validation MoC
only; ties prefer shorter epochs, smaller p, then smaller smoothing windows. Main runs require
a compatible selection. B0 validation selects one common epoch budget for every method;
B1/proposed p and B2 smoothing are selected at that budget. B2 trains on GT and smooths
observations; the in-sample ablation inherits the proposed method's p.

Tuning uses `folds/<dataset>/split<k>/tuning/`: its training videos exclude the outer tuning
subjects, and its inner segmenter folds exclude those subjects too. Tuning models, labels and
anticipator runs have separate `tuning/` namespaces. The full workflow therefore requires extra
segmenter training beyond the proposal's original 45-model estimate.

Main training uses **prefix-only cuts** by default. B1 randomly shifts boundaries, swaps whole
segments, splits and merges segments, calibrated against OOF frame error and segment count.
Calibration searches a bounded subset, then verifies achieved statistics on every training cut.
The profile reports residuals and a `matched` flag (frame-error tolerance 0.03, segment-ratio
tolerance 0.15). If false, increase `--calibration-prefixes` / `--calibration-candidates` and inspect
the residuals before calling B1 a matched baseline. Its random labels are fixed per video/cut;
p-mixing is redrawn each epoch. No test errors are used for calibration or selection.

The runner evaluates B0 on the tuning holdout first. It trains B1 and proposed candidates only
at the selected epoch budget. After tuning fixes all settings, the official phase evaluates B0
and B2 on held-out prefixes before training its fold segmenters. Those scores enter
`results/benchmark/results.csv` while the other methods prepare their training observations.
Both phases export the configured out-of-fold training observations. The main phase also
exports the in-sample source. Call
`segmentation.run_split` without `--regime` to generate all diagnostic layouts.

During tuning, run `python -m experiments.checkpoint_validation --dataset breakfast --split 1`
to score the latest completed segmentation epoch. It checks subject isolation, freezes the
weights, and writes the model, prefix labels and metrics together under
`results/diagnostics/breakfast/split1/tuning/segmenter-epoch-<epoch>/`. These diagnostics
use only the tuning holdout. The experiment runner selects settings using its own tuning CSV.
Clean-label B0 candidates can train in advance with the same run directory, tuning bundles,
method and training settings. Concurrent training calls for one run wait for the active writer.
The runner reuses the saved weights when the final prefix labels are ready.

To replay the Breakfast epoch-7 observation comparison with the 10-epoch baseline, use
the saved tuning run and write its window scores beside the checkpoint diagnostic.

```bash
diagnostic=results/diagnostics/breakfast/split1/tuning/segmenter-epoch-7
python -m anticipation.evaluate --run-dir runs/benchmark/breakfast/split1/tuning/B0_e10/seed0 \
    --eval-source gt --eval-source "epoch7=prefix:$diagnostic/prefix" \
    --results "$diagnostic/B0_e10.csv" --device cpu
```

Rerunning resumes interrupted training from the last completed epoch. During cut export,
the runner records each completed video and resumes with the remaining videos after an
interruption. A second experiment runner targeting the same dataset and model root exits
while the first is active. Model settings,
bundle/mapping fingerprints and exported-label provenance are checked. Incompatible outputs
raise an error; use separate `--models`, `--labels`, `--runs-dir` and `--output` directories for
different protocols. Nonstandard stage counts get separate segmenter/label subdirectories.
Completed legacy models are checked against their recorded settings; old exports without
provenance are regenerated. Old models cannot gain retrospective input-content verification.

### Error ablations and segmenter stress test

Two diagnostics reuse the selected 50Salads split 1 settings. Both use the same 30 training
videos and the same 10 validation videos from five held-out subjects. To compare timing errors
and class errors, supply the mixed-error B1 checkpoint selected on that fold.

```bash
python -m experiments.error_ablation \
    --reference-run runs/benchmark/50salads/split1/tuning/B1_p0.5_e10/seed0 --device cpu
```

| Errors used in B1 training | Frame error on training prefixes | Segments per GT segment | Validation MoC with GT | Validation MoC with MS-TCN |
|---|---:|---:|---:|---:|
| Mixed | 25.96% | 1.411 | 26.62% | 13.63% |
| Timing only | 23.56% | 1.000 | 18.46% | 11.13% |
| Class only | 23.15% | 1.000 | 20.50% | 11.40% |

All three matched the measured frame error of 24.68% within three percentage points. Only
the mixed generator also matched the measured segment-count ratio of 1.377. The two isolated
generators preserve segment count by design. With predicted observations, the class-only
minus timing-only difference was +0.28 MoC points (paired 95% subject interval −5.37 to
+5.90). Each score averages eight observation and forecast windows for one training seed.
[Validation scores and paired comparisons](results/diagnostics/50salads/split1/tuning/corruption/seed0/summary.json)

To measure sensitivity to the segmenter, train the single-stage alternative on the same videos
as the reference MS-TCN. Then score the frozen B0, mixed B1 and proposed checkpoints on both
sets of prefix predictions.

```bash
python -m segmentation.run_split --dataset 50salads --split 1 --phase tuning \
    --regime cuts --full-only --stages 1 --epochs 50 --models models/mstcn/stages1 \
    --labels labels/stages1 --device cpu
root=runs/benchmark/50salads/split1/tuning
python -m experiments.segmenter_stress \
    --single-stage-prefix labels/stages1/50salads/mstcn/split1/tuning \
    --run-dir "$root/B0_e10/seed0" "$root/B1_p0.5_e10/seed0" "$root/proposed_p1_e10/seed0" \
    --out results/diagnostics/50salads/split1/tuning/segmenter-stress.json --device cpu
```

| Frozen anticipator | Four-stage input MoC | One-stage input MoC | Change in points (paired 95% interval) |
|---|---:|---:|---:|
| B0, trained on ground truth | 14.31% | 14.51% | +0.20 (−9.87 to +3.31) |
| B1, trained with mixed synthetic errors | 13.63% | 14.85% | +1.22 (−2.82 to +3.80) |
| Proposed, trained on out-of-fold predictions | 16.02% | 16.00% | −0.02 (−3.51 to +3.18) |

On the validation prefixes, the single-stage segmenter labelled more frames correctly at both
observation fractions. It also produced 4.96 segments per ground-truth segment, compared with
1.14 for the four-stage model. All three paired anticipation intervals include zero. Both
segmenters reproduced their 20 exported prefixes frame for frame when replayed on CPU.
[Stress-test scores](results/diagnostics/50salads/split1/tuning/segmenter-stress.json)
and [segmenter error figure](results/diagnostics/50salads/split1/tuning/segmenter-errors.svg).

## Segmentation (`segmentation/`)

MS-TCN ported from github.com/yabufarha/ms-tcn (same architecture, loss, hyperparameters and
module names; `tests/test_segmentation.py` checks it and the Acc/Edit/F1 metrics against the
original code).

```bash
# Subject-disjoint folds inside each training split (committed under folds/)
python -m segmentation.folds --dataset breakfast

# Everything for one split: full-split + fold MS-TCNs, all label exports; rerun to resume
python -m segmentation.run_split --dataset 50salads --split 1
python -m segmentation.run_split --dataset breakfast --split 1 --full-only   # gap check first

# Prepare the in-sample control as soon as the official full-training model is ready.
python -m segmentation.run_split --dataset 50salads --split 1 --regime cuts --in-sample-only

# Verify all training cuts and replay one prefix with each contributing model.
python -m segmentation.verify_cuts --dataset 50salads --split 1 --kind oof \
    --directory labels/50salads/oof_cuts/split1 --out results/validation/50salads-split1-main-oof.json

# Single runs
python -m segmentation.train --dataset breakfast --bundle folds/breakfast/split1/train_without_fold0.bundle \
    --out models/mstcn/breakfast/split1/fold0 [--stages 1] [--save-epochs 30 40]
python -m segmentation.predict --dataset breakfast --model models/mstcn/breakfast/split1/fold0 \
    --bundle folds/breakfast/split1/fold0.bundle --mode cuts --out labels/breakfast/oof_cuts/split1
```

`run_split` writes, under `labels/<dataset>/<name>/split<k>/`:

| Name | Videos | Model | Mode | Use |
|---|---|---|---|---|
| `mstcn` | test | full split | prefix | test-time observations |
| `mstcn_whole` | test | full split | full | segmentation metrics only — sees future frames, never an anticipator input |
| `in_sample`, `in_sample_cuts` | training | full split | full, cuts | in-sample ablation |
| `oof`, `oof_cuts` | training | the fold model that did not train on it | full, cuts | proposed method |
| `tune` | tuning fold | its fold model | prefix | observations for tuning p / epochs |

`full` and `prefix` folders contain `metrics.json` (Acc, Edit, F1@10/25/50). `--stages 1` trains the
weaker single-stage TCN for the stress test; `--save-epochs` keeps earlier checkpoints for an
error bank.

## Anticipator (`anticipation/`)

PyTorch port of the RNN anticipator of Abu Farha et al. (CVPR 2018). Training variants differ
only in where the observed labels come from (`--train-source`) and how often they are used
instead of ground truth (`--p`, per example and epoch). Targets are always ground truth.

```bash
# B0: train on ground truth, test on ground truth and on MS-TCN outputs
python -m anticipation.train --dataset breakfast --split 1 --method B0 --seed 0 \
    --eval-source gt --eval-source mstcn=prefix:labels/breakfast/mstcn/split1

# Proposed: out-of-fold segmenter labels with probability 0.5 (B1, ablations: same with another source)
python -m anticipation.train --dataset breakfast --split 1 --method proposed_p0.5 --seed 0 \
    --train-source cuts:labels/breakfast/oof_cuts/split1 --p 0.5 \
    --eval-source gt --eval-source mstcn=prefix:labels/breakfast/mstcn/split1

# Re-evaluate a trained run later, e.g. once new segmenter outputs exist
python -m anticipation.evaluate --run-dir runs/breakfast/split1/B0/seed0 \
    --eval-source weak=prefix:labels/breakfast/single_stage/split1

# Tuning (choose p, epochs): train without the tuning fold, score on it, keep it out of the main results
python -m segmentation.run_split --dataset breakfast --split 1 --phase tuning
python -m anticipation.train --dataset breakfast --split 1 --method proposed_p0.5 --seed 0 \
    --phase tuning --train-source cuts:labels/breakfast/oof_cuts/split1/tuning --p 0.5 \
    --train-bundle folds/breakfast/split1/tuning/train.bundle \
    --test-bundle folds/breakfast/split1/tuning/test.bundle \
    --eval-source gt --eval-source mstcn=prefix:labels/breakfast/mstcn/split1/tuning
```

Each run writes `runs/<dataset>/split<k>/<method>/seed<s>/` with `config.json`, `model.pt`,
`log.csv` and `predictions/<source>__<eval set>.npz` (future frames keyed
`<video>/obs<alpha>-pred<beta>`, for bootstrap and failure analysis). MoC rows are appended to
`results/results.csv`: `dataset, split, method, obs_source, eval_set, seed, alpha, beta, moc`.
Rows are upserted by this experiment key. Tuning defaults to `results/tuning.csv`; re-evaluation
uses the saved evaluation bundle, source list and results path unless explicitly overridden.
Prediction sidecars record model/bundle fingerprints and the class mapping.

### Label files from the segmentation side

One class name per line, same names as `mapping.txt`:

| Source | Path passed | Files |
|---|---|---|
| `full:DIR` | e.g. `labels/breakfast/oof/split1` | `DIR/<video>.txt`, one label per frame of the **whole** video |
| `prefix:DIR` | e.g. `labels/breakfast/mstcn/split1` | `DIR/obs0.2/<video>.txt`, `DIR/obs0.3/<video>.txt`, exactly `int(alpha * N)` labels, produced from those frames only |
| `cuts:DIR` | e.g. `labels/breakfast/oof_cuts/split1` | `DIR/<video>.npz`, one array per training cut t (`examples.cut_points`), produced from those t frames only |

Training cuts each video at many points, so training sources are `full:` or `cuts:`. Test-time
segmenter outputs are `prefix:`, as in the original protocol.

**Truncation regime:** `oof_cuts` (`cuts:`) is the main training source: each cut is labelled from
its prefix only, as at test time. `oof` (`full:`) uses future training context and is available as
an ablation. Whole-video test labels are for segmentation metrics only.

Additional sources: `corrupt:PROFILE.json` for calibrated B1 training, and
`smooth:15:prefix:DIR` for B2 observations. Corruption profiles reject videos outside their
training bundle. `python -m anticipation.corruption --help` also exposes synthetic boundary-only
and class-only variants. Earlier segmenter checkpoints can be exported with `--weights epoch-30.pt`.

### Faithfulness to the original code

`tests/test_reference.py` checks training examples, recursive prediction and MoC against
transcriptions of github.com/yabufarha/anticipating-activities. Hyperparameters are the
original defaults (GRU 2×256, 25 segments, lengths in units of N/6, 10 cuts per segment,
Adam 1e-3, batch 512, 20 epochs), except lengths in units of N/20 on 50Salads: with N/6 its
~20 short segments give length targets so small that the ReLU length outputs collapse to zero.
Deliberate differences:

- More than 25 observed segments: we keep the **last** 25. The original prediction code feeds the
  first 25, which would punish over-segmented segmenter outputs and inflate the gap.
- Examples are reshuffled every epoch (the original shuffles once).
- The GRU uses PyTorch's default initialisation; the linear layers use the original's
  (normal σ = 0.1, bias 0.1).
- With predicted observations, the video length N comes from the ground-truth file (the
  original estimates it as `int(len(observed) / alpha)`).
- A training cut with nothing observed (t = 0) uses ground-truth input for the source too.

MoC is per-class accuracy pooled over all test videos, averaged over the classes present in
the ground truth of the scored frames, as in the original `eval.py`.

The reference tests establish consistency of examples, recursion and metrics; they do not
establish numerical equivalence between the TensorFlow and PyTorch GRU training procedures.
At evaluation time the GRU forecasts the longest requested horizon once per observed prefix.
Each shorter horizon uses the corresponding leading frames of that forecast.

## Analysis

```bash
python -m analysis.report --results results/results.csv --out results/analysis --published-references
python -m analysis.report --results results/benchmark/results.csv --out results/benchmark/analysis --paired-dataset 50salads
python -m analysis.compare --dataset 50salads --splits 1 --seeds 0 \
    --baseline B0 --method B0 --baseline-source mstcn --source gt --out results/analysis/baseline-gap.json
python -m analysis.compare --dataset 50salads --splits 1 --seeds 0 \
    --runs-dir runs/benchmark --baseline B0 --method proposed --source mstcn --out results/benchmark/analysis/comparison.json
python -m analysis.failures --run-dir runs/benchmark/50salads/split1/proposed/seed0 \
    --source mstcn --out results/analysis/failures
python -m analysis.errors --dataset 50salads --split 1 \
    --source cuts:labels/50salads/oof_cuts/split1 --out results/analysis/oof-errors.json
python -m analysis.errors --dataset 50salads --split 1 --mode prefix \
    --source prefix:labels/50salads/mstcn/split1 --out results/analysis/50salads-B0-observation-errors.json
python -m analysis.error_plot --series "Official test" results/analysis/50salads-B0-observation-errors.json \
    --out results/analysis/50salads-B0-observation-errors.svg
python -m analysis.timeline --dataset 50salads --video rgb-01-1 \
    --prediction B0=runs/50salads/split1/B0/seed0/predictions/mstcn__test.split1.npz \
    --out results/analysis/timeline.svg
```

Summary tables average eight settings, then weight splits equally, and report SD across seeds.
Tuning/custom bundles are excluded. Comparisons recompute pooled per-class accuracy after each
paired resample, clustering Breakfast camera views and repeated 50Salads sessions by subject.
Splits are resampled independently and then equally averaged. Intervals are conditional on the
listed training seeds; seed variability is shown separately in the summary. `--unit video`
provides the originally planned video bootstrap. Gap recovery is undefined when B0's GT gap
is nonpositive. Main orchestration writes predicted-input comparisons and the proposed-vs-B0
GT comparison automatically. Failure CSVs leave transition fields blank for censored horizons.

`analysis.report` also writes `observation-gap.csv` with one row per matched split, seed and
anticipation window, and `observation-gap.md` with the eight-window average. The segmentation
figure shows pooled frame error, mean edit score per observation, final-frame error and the
predicted-to-ground-truth segment-count ratio. Observed prefixes are broken down by observation
fraction. Each phase of a new benchmark run plots out-of-fold training cuts alongside held-out prefixes.

With `--published-references`, the report writes `reference-comparison.md` and its CSV with
local and published scores for every prediction horizon. It records observation type and split
coverage for each row. Published aggregates come from Table 1 of each paper. Local paired
comparisons still use saved per-video predictions. [RNN paper](https://openaccess.thecvf.com/content_cvpr_2018/papers/Abu_Farha_When_Will_You_CVPR_2018_paper.pdf) · [FUTR paper](https://openaccess.thecvf.com/content/CVPR2022/papers/Gong_Future_Transformer_for_Long-Term_Action_Anticipation_CVPR_2022_paper.pdf)

See `experiments/PROTOCOL.md` for definitions and remaining research decisions.

## Tests

```bash
python -m unittest discover -s tests -t .
```

Tests cover original-reference behavior, synthetic integration, nested isolation, result
upserts, saved holdouts, corruption constraints, paired-bootstrap invariants and checkpoint
recovery. CI also runs the full synthetic workflow without downloading benchmark data.
