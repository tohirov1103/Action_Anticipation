"""Assemble the local research report from verified official scores and paired intervals."""

import csv
import json

from analysis.final_study import METHODS, SPLITS
from anticipation.artifacts import atomic_text


def write_report(analysis, out):
    with (analysis / "summary.csv").open(newline="") as stream:
        scores = {(r["dataset"], r["method"], r["obs_source"]): r for r in csv.DictReader(stream)}
    with (analysis / "calibration.csv").open(newline="") as stream:
        misses = [r for r in csv.DictReader(stream) if r["matched"] == "False"]

    lines = ["# Training for action anticipation with measured segmentation errors", "",
             "Can a label-based anticipator forecast future actions more accurately when it trains on "
             "the errors its segmenter makes on unseen subjects?", "", "## Study design", "",
             "We evaluated the official subject splits of Breakfast (48 labels) and 50Salads (19 labels). "
             "A four-stage MS-TCN labeled observed prefixes using released I3D features. A two-layer GRU "
             "forecast future action labels and durations. Ground truth supplied all training targets. "
             "Each training split had its own subject-disjoint tuning holdout for the epoch budget, mixing "
             "probability and smoothing threshold. The main runs reused these seed-0 selections. "
             "[Selected settings for each split](../analysis/selected-settings.json)", "",
             "B0 trained on clean labels. B1 trained with simulated segment errors. B2 applied smoothing "
             "to the predicted inputs of a clean-trained model. In-sample training used labels from a "
             "segmenter trained on the same videos. Proposed training used labels from a segmenter that "
             "held out each training video's subject. [Training and evaluation protocol](../../../experiments/PROTOCOL.md)",
             "", "## Official test scores", "",
             "Scores are mean-over-classes accuracy (%). Each split pools frame counts over test videos "
             "and weights each of the eight observation and forecast windows equally. Each official split "
             "receives equal weight. The table gives the mean and sample standard deviation across training seeds.", "",
             "| Dataset | Method | Splits | Seeds | Predicted inputs | Clean inputs |",
             "|---|---|---|---:|---:|---:|"]
    for name in SPLITS:
        for method in METHODS:
            predicted, clean = (scores[name, method, src] for src in ("mstcn", "gt"))
            estimates = [f"{float(r['mean_moc']):.2f} ± {float(r['sd_moc']):.2f}"
                         if r["sd_moc"] else f"{float(r['mean_moc']):.2f} (one seed)" for r in (predicted, clean)]
            lines.append(f"| {name} | {method} | {clean['splits']} | {clean['n_seeds']} | "
                         f"{estimates[0]} | {estimates[1]} |")
    lines.extend(["", "## Paired effects", "",
                  "Positive differences favor the proposed method. The 95% percentile intervals use 2,000 "
                  "paired resamples of subjects within each split and hold the trained seeds fixed.", "",
                  "| Dataset | Comparator | Observations | Difference (points) | Paired 95% interval |",
                  "|---|---|---|---:|---:|"])
    findings, clears = [], []
    for name in SPLITS:
        for baseline, source in (("B0", "mstcn"), ("B1", "mstcn"), ("in_sample", "mstcn"), ("B0", "gt")):
            effect = json.loads((analysis / f"{name}-proposed-vs-{baseline}-{source}.json").read_text())
            delta, (low, high) = effect["difference_points"], effect["ci95"]
            label = "predicted" if source == "mstcn" else "clean"
            lines.append(f"| {name} | {baseline} | {label} | {delta:+.2f} | {low:+.2f} to {high:+.2f} |")
            if baseline in ("B0", "B1") and source == "mstcn":
                clears.append(low > 0)
            if (baseline, source) == ("B0", "mstcn"):
                ratio = effect["gap_recovered"]
                recovery = "undefined because the gap was nonpositive" if ratio is None else f"{ratio:.2f} times that gap"
                findings.append(f"On {name}, the B0 clean-minus-predicted gap was "
                                f"{effect['baseline_gt_gap_points']:+.2f} points. The fraction recovered was {recovery}.")
            if source == "gt":
                margin = ("above" if low > -1 else "below" if high < -1 else "overlapping")
                findings.append(f"On clean {name} inputs, the interval was {margin} the planned −1 point margin.")
    lines.extend(["", *[line + "\n" for line in findings],
                  "All four primary intervals clear zero." if all(clears) else
                  f"{sum(clears)} of the four primary intervals clear zero. The planned criterion for a gain "
                  "over both B0 and B1 on both datasets was unmet.", "",
                  "## Calibration and interpretation", ""])
    if misses:
        phases = ", ".join(f"{r['dataset']} split {r['split']} ({r['phase']})" for r in misses)
        lines.append(f"The simulated control missed at least one calibration tolerance on {phases}. "
                     "These comparisons measure performance against the fitted simulator. A claim that "
                     "the simulator matched both error statistics throughout the study would be unsupported.")
    else:
        lines.append("All tuning and official-training simulations met the tolerances on frame error "
                     "and segment-count ratio. Other characteristics of segmentation errors may still differ.")
    lines.extend(["", "The frame-error tolerance was 0.03 and the segment-count ratio tolerance was 0.15. "
                  "[Measured and simulated errors for every split and phase](../analysis/calibration.csv)", "",
                  "The protocol uses known video length. Upstream temporal context in precomputed features "
                  "limits claims about online use. Published comparisons differ in observation type, and the "
                  "50Salads label set includes start and end labels. The gain-to-gap ratio is descriptive. "
                  "[Published RNN and FUTR results by horizon](../analysis/reference-comparison.md)", "",
                  "## Figures and supporting results", ""])
    for name in SPLITS:
        lines.append(f"- {name} — [paired comparisons](../analysis/{name}-paired-comparisons.md) and "
                     f"[effects by training seed](../analysis/{name}-seed-effects.svg)")
    lines.extend(["", "[All official window scores](../analysis/results.csv) · "
                  "[B0 observation gaps](../analysis/observation-gap.csv) · "
                  "[Reproduction instructions](../../../experiments/REPRODUCE.md)", ""])
    atomic_text(out / "REPORT.md", "\n".join(lines))
