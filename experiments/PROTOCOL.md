# Implemented experiment protocol

These are implementation defaults, not a claim of preregistration. The existing B0 test runs
predate this document. Lecturer approvals, literature verification and dataset licence review
remain team responsibilities recorded in `TASKS.md`.

## Inputs and partitioning

Use the release's 48 Breakfast classes and 19 50Salads classes, including its start/end labels.
Official test subjects remain held out. Outer fold 0 of each official training split is the
tuning holdout; inner subject-disjoint folds are built inside the remaining training subjects.
No segmenter used to generate tuning-phase training inputs is trained on tuning subjects.
After selection, main OOF segmenters train within the entire official training split.

Frozen I3D features are inputs to MS-TCN; the anticipator receives only observed action labels
and segment lengths. The main regime segments every training prefix independently. Total
video length is known for duration normalisation and evaluation, an inherited protocol limitation.
Precomputed features may contain temporal context from their upstream extraction; the code
cannot establish raw-video causality from the released features alone.

## Segmenter and anticipator

The first MS-TCN stage maps 2,048-dimensional features to frame-level action scores. Three
refinement stages each receive the preceding stage's class probabilities. Every stage has
ten residual temporal convolutions with 64 channels, kernel width three, and dilations doubling
from 1 to 512. We train for 50 epochs with Adam at 0.0005, using one video per update. Each
stage contributes frame-level cross-entropy and a temporal smoothing loss. The latter averages
squared differences between consecutive log probabilities, clips those differences after squaring
at 16, and has weight 0.15. We use every Breakfast feature and every second 50Salads feature.
For 50Salads we repeat predicted labels to restore the original frame rate.

The anticipation model reduces an observed prefix to its most recent 25 action segments and
right-pads shorter sequences. Each input combines a one-hot class label with duration measured
in units of one sixth of the video's length on Breakfast or one twentieth on 50Salads. A
128-unit projection feeds a two-layer GRU with 256 hidden units per layer. The output at the
last sequence position supplies the next-class logits and two nonnegative duration estimates.
We use next-class cross-entropy plus the mean squared error of the two durations, and train
with Adam at 0.001 in batches of 512 examples.

For each ground-truth segment with a successor, we sample ten training cuts at the midpoints of
ten equal parts of its duration. The duration targets are the remaining length of the current
segment and the observed length of its successor at the same fractional cut. The final segment
uses its full length as the successor target. During forecasting, each step extends the current
action and appends the predicted next action according to the two duration estimates. If both
estimates truncate to zero frames, the current label fills the remaining horizon. Shorter
evaluation windows use the leading frames of the forecast for the longest requested horizon.

## Compared methods

| Method | Anticipator training observations | Test observations |
|---|---|---|
| B0 | Ground truth | Ground truth and prefix MS-TCN |
| B1 | Ground truth mixed with calibrated random segment corruption | Ground truth and prefix MS-TCN |
| Proposed | Ground truth mixed with OOF prefix MS-TCN | Ground truth and prefix MS-TCN |
| B2 | Ground truth | Ground truth and smoothed prefix MS-TCN |
| In-sample | Ground truth mixed with prefix predictions from a segmenter trained on that video | Ground truth and prefix MS-TCN |

Training targets are always GT. p is the probability of using the alternative observed input,
sampled independently per example each epoch. B1 corruption is deterministic per seed/video/cut
and uses uniform random alternative class choices, not the measured class-confusion matrix.
The matrix is exported for analysis.

## Diagnostic comparisons

The timing-only and class-only controls use the mixed B1 checkpoint's training subjects, source,
mixing probability, epoch budget and seed. Timing-only corruption moves boundaries while keeping
every action in its original order for at least one frame. Class-only corruption substitutes whole
action labels while preserving every boundary. Both preserve segment count, so the frame-error
match and the segment-count match are reported separately. We compare these synthetic errors
on the same evaluation videos with both clean and predicted observations. The paired intervals
use the predicted observations.

The cross-segmenter diagnostic varies the number of MS-TCN stages at evaluation. We train a
one-stage segmenter with the reference segmenter's training videos, seed, frame sampling,
learning rate and epoch budget. Each frozen anticipator receives both sets of held-out prefix
labels. We measure frame accuracy on the observed frames and mean-over-classes accuracy on the
future frames. Positive paired differences mean higher anticipation accuracy with the one-stage
segmenter. The initial diagnostics use the split 1 tuning holdout and seed 0.

## Selection and uncertainty

Default selection grids: p in {0.5, 1}; epochs in {10, 20}; B2 short-segment thresholds in
{5, 15, 30} original-frame units. Select each method on mean validation MoC across the eight
settings and supplied seeds. B0 chooses a single epoch budget shared by all methods; select
B1/proposed p and B2 windows at that fixed budget. Deterministic ties prefer shorter training,
smaller p/window. In-sample inherits the proposed selection. Source seeds and anticipator seeds are separate:
the default corruption profile seed is 0, while anticipator seeds are 0–4.

Primary score: MoC over classes present in the scored GT, pooled across test videos for each
setting, then mean across alpha={0.2,0.3} and beta={0.1,0.2,0.3,0.5}, then equal-weight splits.
Report mean and sample SD across training seeds. One seed has no SD estimate.

Paired bootstrap: use identical subject resamples for both methods and all training seeds,
stratified by official split, recomputing class counts and MoC on each draw. Default 2,000 draws
and 95% percentile intervals. These intervals describe sampling uncertainty conditional on the
trained seeds. Published comparisons must include seed variability and exact split coverage.

Gap recovered = (proposed predicted-input MoC − B0 predicted-input MoC) /
(B0 GT-input MoC − B0 predicted-input MoC). Report undefined for a nonpositive denominator.
Report the proposed-vs-B0 GT difference separately against the planned one-point tolerance.
Do not describe this operational gain as an identified causal decomposition of information loss.

B1 matching tolerance is 0.03 absolute frame error and 0.15 absolute segment-count ratio.
The profile verifies both on all training cuts and records any mismatch. A failed match must
be reported or recalibrated, and cannot support a matched-corruption claim.

### Breakfast official comparison, 24 November 2026

This run uses the saved split 1 tuning selection for all five methods and seeds 0–4.
The selection and analysis plan were recorded after Breakfast validation, the clean-label
baseline reproduction and the 50Salads split 1 results were available, and before this
official Breakfast method comparison. Complete the split with these settings regardless
of the size of the official baseline gap. Report the gap alongside the paired method
differences. The simulated-error control missed its frame-error tolerance during tuning.
Check its separately fitted official-training profile and report both calibration outcomes.

For the final cross-dataset assessment, compare proposed training with B0 and B1 on
predicted observations in each dataset, averaging all its official splits. A gain is
supported when the paired 95% interval for each difference lies above zero. For the
planned clean-observation check, report the proposed-minus-B0 difference and its interval
against the −1 percentage-point margin. Report split 1 as an interim result.

## Remaining research work

The fixed-setting five-seed comparison covers 50Salads split 1. Run the remaining official
splits and the Breakfast comparisons to assess generalisation. Any later decision to switch
to the low-label fallback requires a documented gap threshold before further adaptive
test analysis. Complete the remaining literature and licence checks, and write the research report
from actual output artifacts. The horizon table generated by `analysis.report --published-references`
includes the published RNN and FUTR rows, their input types, split coverage and class-mapping caveats.
Synthetic smoke tests and their figures must be labelled synthetic and excluded from the report.
