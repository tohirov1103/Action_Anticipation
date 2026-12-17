# Training for action anticipation with measured segmentation errors

Can a label-based anticipator forecast future actions more accurately when it trains on the errors its segmenter makes on unseen subjects?

## Study design

We evaluated the official subject splits of Breakfast (48 labels) and 50Salads (19 labels). A four-stage MS-TCN labeled observed prefixes using released I3D features. A two-layer GRU forecast future action labels and durations. Ground truth supplied all training targets. Each training split had its own subject-disjoint tuning holdout for the epoch budget, mixing probability and smoothing threshold. The main runs reused these seed-0 selections. [Selected settings for each split](../analysis/selected-settings.json)

B0 trained on clean labels. B1 trained with simulated segment errors. B2 applied smoothing to the predicted inputs of a clean-trained model. In-sample training used labels from a segmenter trained on the same videos. Proposed training used labels from a segmenter that held out each training video's subject. [Training and evaluation protocol](../../../experiments/PROTOCOL.md)

## Official test scores

Scores are mean-over-classes accuracy (%). Each split pools frame counts over test videos and weights each of the eight observation and forecast windows equally. Each official split receives equal weight. The table gives the mean and sample standard deviation across training seeds.

| Dataset | Method | Splits | Seeds | Predicted inputs | Clean inputs |
|---|---|---|---:|---:|---:|
| breakfast | B0 | 1,2,3,4 | 5 | 6.47 ± 0.26 | 47.36 ± 0.76 |
| breakfast | B1 | 1,2,3,4 | 5 | 7.71 ± 0.17 | 50.59 ± 1.11 |
| breakfast | B2 | 1,2,3,4 | 5 | 8.40 ± 0.19 | 47.35 ± 0.75 |
| breakfast | in_sample | 1,2,3,4 | 5 | 10.06 ± 0.18 | 47.53 ± 0.61 |
| breakfast | proposed | 1,2,3,4 | 5 | 9.23 ± 0.33 | 47.99 ± 0.82 |
| 50salads | B0 | 1,2,3,4,5 | 5 | 16.06 ± 0.80 | 21.50 ± 1.53 |
| 50salads | B1 | 1,2,3,4,5 | 5 | 17.73 ± 1.03 | 23.86 ± 1.41 |
| 50salads | B2 | 1,2,3,4,5 | 5 | 16.25 ± 1.05 | 21.50 ± 1.53 |
| 50salads | in_sample | 1,2,3,4,5 | 5 | 16.59 ± 1.15 | 21.36 ± 1.26 |
| 50salads | proposed | 1,2,3,4,5 | 5 | 17.84 ± 1.21 | 23.33 ± 1.22 |

## Paired effects

Positive differences favor the proposed method. The 95% percentile intervals use 2,000 paired resamples of subjects within each split and hold the trained seeds fixed.

| Dataset | Comparator | Observations | Difference (points) | Paired 95% interval |
|---|---|---|---:|---:|
| breakfast | B0 | predicted | +2.77 | +2.57 to +3.36 |
| breakfast | B1 | predicted | +1.52 | +1.22 to +2.03 |
| breakfast | in_sample | predicted | -0.83 | -1.18 to -0.44 |
| breakfast | B0 | clean | +0.63 | -0.80 to +1.42 |
| 50salads | B0 | predicted | +1.78 | +0.02 to +3.36 |
| 50salads | B1 | predicted | +0.11 | -2.12 to +2.04 |
| 50salads | in_sample | predicted | +1.24 | -0.64 to +3.29 |
| 50salads | B0 | clean | +1.82 | -0.16 to +3.53 |

On breakfast, the B0 clean-minus-predicted gap was +40.89 points. The fraction recovered was 0.07 times that gap.

On clean breakfast inputs, the interval was above the planned −1 point margin.

On 50salads, the B0 clean-minus-predicted gap was +5.45 points. The fraction recovered was 0.33 times that gap.

On clean 50salads inputs, the interval was above the planned −1 point margin.

3 of the four primary intervals clear zero. The planned criterion for a gain over both B0 and B1 on both datasets was unmet.

## Calibration and interpretation

The simulated control missed at least one calibration tolerance on breakfast split 1 (tuning), breakfast split 1 (main), breakfast split 2 (tuning), breakfast split 2 (main), breakfast split 3 (main), breakfast split 4 (main), 50salads split 2 (main), 50salads split 3 (tuning), 50salads split 4 (tuning), 50salads split 4 (main). These comparisons measure performance against the fitted simulator. A claim that the simulator matched both error statistics throughout the study would be unsupported.

The frame-error tolerance was 0.03 and the segment-count ratio tolerance was 0.15. [Measured and simulated errors for every split and phase](../analysis/calibration.csv)

The protocol uses known video length. Upstream temporal context in precomputed features limits claims about online use. Published comparisons differ in observation type, and the 50Salads label set includes start and end labels. The gain-to-gap ratio is descriptive. [Published RNN and FUTR results by horizon](../analysis/reference-comparison.md)

## Figures and supporting results

- breakfast — [paired comparisons](../analysis/breakfast-paired-comparisons.md) and [effects by training seed](../analysis/breakfast-seed-effects.svg)
- 50salads — [paired comparisons](../analysis/50salads-paired-comparisons.md) and [effects by training seed](../analysis/50salads-seed-effects.svg)

[All official window scores](../analysis/results.csv) · [B0 observation gaps](../analysis/observation-gap.csv) · [Reproduction instructions](../../../experiments/REPRODUCE.md)
