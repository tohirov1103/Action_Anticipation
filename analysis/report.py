"""Summarise the eight-setting primary metric without mixing tuning and test rows."""

import argparse
import csv
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from anticipation.artifacts import atomic_text
from anticipation.protocol import ALPHAS, BETAS


def official_scores(path):
    groups, seen = defaultdict(dict), set()
    with Path(path).open(newline="") as stream:
        for row in csv.DictReader(stream):
            identity = tuple(row[k] for k in ("dataset", "split", "method", "obs_source", "eval_set", "seed", "alpha", "beta"))
            if identity in seen:
                raise ValueError(f"duplicate result key: {identity}")
            seen.add(identity)
            # Holdouts and custom bundles must never enter the official test report.
            if row["eval_set"] != f"test.split{row['split']}":
                continue
            key = tuple(row[k] for k in ("dataset", "method", "obs_source", "seed"))
            values = groups[key].setdefault(row["split"], {})
            window = float(row["alpha"]), float(row["beta"])
            if window in values:
                raise ValueError(f"duplicate official result window: {identity}")
            values[window] = float(row["moc"])
    expected = {(a, b) for a in ALPHAS for b in BETAS}
    for (dataset, method, source, seed), splits in sorted(groups.items()):
        for split, values in splits.items():
            if set(values) != expected or not all(np.isfinite(v) and 0 <= v <= 100 for v in values.values()):
                raise ValueError(f"incomplete/invalid setting grid: {dataset}/{method}/{source}/seed{seed}/split{split}")
    return groups


def summarize(groups):
    primary = defaultdict(dict)
    for (dataset, method, source, seed), splits in groups.items():
        primary[dataset, method, source][seed] = (set(splits), float(np.mean([np.mean(list(v.values())) for v in splits.values()])))
    output = []
    for (dataset, method, source), seeds in sorted(primary.items()):
        split_sets = [splits for splits, _ in seeds.values()]
        if any(s != split_sets[0] for s in split_sets):
            raise ValueError(f"unequal split coverage between seeds: {dataset}/{method}/{source}")
        values = [v for _, v in seeds.values()]
        output.append(dict(dataset=dataset, method=method, obs_source=source, splits=",".join(sorted(split_sets[0])),
                           n_seeds=len(values), mean_moc=float(np.mean(values)),
                           sd_moc=float(np.std(values, ddof=1)) if len(values) > 1 else None))
    return output


def summary_rows(path):
    return summarize(official_scores(path))


def write_gap_table(groups, out):
    """Pair B0 sources within the same official split, seed and anticipation window."""
    csv_output = io.StringIO(newline="")
    writer = csv.writer(csv_output)
    writer.writerow(["dataset", "split", "seed", "alpha", "beta", "gt_moc", "mstcn_moc", "gap_points"])
    lines = ["# B0 observation gap", "",
             "Each row averages eight anticipation windows on the same split and training seed. "
             "A positive gap means the anticipator scored higher with ground-truth observations.", "",
             "| Dataset | Split | Seed | Ground truth (%) | MS-TCN (%) | Gap (points) |",
             "|---|---:|---:|---:|---:|---:|"]
    paired = []
    for (dataset, method, source, seed), gt in sorted(groups.items()):
        if (method, source) != ("B0", "gt"):
            continue
        predicted = groups.get((dataset, method, "mstcn", seed), {})
        for split in sorted(gt.keys() & predicted.keys(), key=int):
            for a in ALPHAS:
                for b in BETAS:
                    g, p = gt[split][a, b], predicted[split][a, b]
                    writer.writerow([dataset, split, seed, a, b, g, p, f"{g - p:.4f}"])
            g, p = np.mean(list(gt[split].values())), np.mean(list(predicted[split].values()))
            paired.append(f"| {dataset} | {split} | {seed} | {g:.2f} | {p:.2f} | {g - p:+.2f} |")
    lines.extend(paired or ["", "No official split and seed has both observation sources yet."])
    atomic_text(out / "observation-gap.csv", csv_output.getvalue())
    atomic_text(out / "observation-gap.md", "\n".join(lines) + "\n")


def write_paired_table(groups, out, dataset):
    """Join the archive-based paired intervals to the official scores for exactly their coverage."""
    rows = []
    for path in sorted(out.glob(f"{dataset}-*-vs-*.json")):
        result = json.loads(path.read_text())
        if result["dataset"] != dataset:
            raise ValueError(f"{path}: comparison dataset differs from filename")
        base, method = result["baseline"], result["method"]
        predicted, reference = result["source"], result["baseline_source"]
        splits, seeds = result["splits"], result["seeds"]
        scores = []
        for name, source in ((base, reference), (method, predicted)):
            try:
                scores.append(float(np.mean([np.mean(list(groups[dataset, name, source, str(seed)][str(split)].values()))
                                             for seed in seeds for split in splits])))
            except KeyError as error:
                raise ValueError(f"{path}: missing official split or seed in results CSV") from error
        difference = result["difference_points"]
        # Each CSV window is rounded to four decimal places. Comparisons use unrounded frame counts.
        if not np.isclose(scores[1] - scores[0], difference, atol=.000101, rtol=0):
            raise ValueError(f"{path}: paired difference disagrees with official CSV")
        low, high = result["ci95"]
        rows.append({"baseline": base, "method": method, "baseline_source": reference, "method_source": predicted,
                     "splits": ",".join(map(str, splits)), "seeds": ",".join(map(str, seeds)),
                     "baseline_moc": scores[0], "method_moc": scores[1], "difference_points": difference,
                     "ci95_low": low, "ci95_high": high, "bootstrap_unit": result["bootstrap_unit"],
                     "seed_difference_sd": result.get("seed_difference_sd"), "gap_recovered": result["gap_recovered"]})
    if not rows:
        raise ValueError(f"no paired comparisons for {dataset} in {out}")
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    lines = [f"# Paired official comparisons for {dataset}", "",
             "Scores are mean-over-classes accuracy (%) averaged across eight windows. Differences and 95% "
             "bootstrap intervals are in percentage points. Intervals are conditional on the listed training seeds. "
             "Seed SD is the sample standard deviation of the paired difference across those seeds.", "",
             "| Method vs baseline | Inputs (method / baseline) | Splits | Seeds | Method | Baseline | Difference | 95% interval | Resampled unit | Seed SD |",
             "|---|---|---|---|---:|---:|---:|---|---|---:|"]
    for row in rows:
        sd = f"{row['seed_difference_sd']:.2f}" if row["seed_difference_sd"] is not None else "—"
        lines.append(f"| {row['method']} vs {row['baseline']} | {row['method_source']} / {row['baseline_source']} "
                     f"| {row['splits']} | {row['seeds']} | {row['method_moc']:.2f} | {row['baseline_moc']:.2f} "
                     f"| {row['difference_points']:+.2f} | {row['ci95_low']:+.2f} to {row['ci95_high']:+.2f} "
                     f"| {row['bootstrap_unit']} | {sd} |")
    atomic_text(out / f"{dataset}-paired-comparisons.csv", output.getvalue())
    atomic_text(out / f"{dataset}-paired-comparisons.md", "\n".join(lines) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results/results.csv")
    parser.add_argument("--out", default="results/analysis")
    parser.add_argument("--published-references", action="store_true",
                        help="also write local and published RNN/FUTR test results by prediction horizon")
    parser.add_argument("--paired-dataset", choices=["breakfast", "50salads"],
                        help="join completed paired comparisons in --out to the matching official CSV scores")
    args = parser.parse_args(argv)
    groups = official_scores(args.results)
    rows = summarize(groups)
    fields = ["dataset", "method", "obs_source", "splits", "n_seeds", "mean_moc", "sd_moc"]
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(Path(args.out) / "summary.csv", output.getvalue())
    lines = ["# Official test results", "", "Primary metric: mean MoC over eight settings, then equal-weight splits; seed SD is sample SD.",
             "A single seed has no SD estimate. Incomplete split coverage is shown explicitly.", "",
             "| Dataset | Method | Observations | Splits | Seeds | Mean MoC | Seed SD |",
             "|---|---|---|---|---:|---:|---:|"]
    for row in rows:
        sd = f"{row['sd_moc']:.2f}" if row["sd_moc"] is not None else "—"
        lines.append(f"| {row['dataset']} | {row['method']} | {row['obs_source']} | {row['splits']} | {row['n_seeds']} | {row['mean_moc']:.2f} | {sd} |")
    atomic_text(Path(args.out) / "summary.md", "\n".join(lines) + "\n")
    write_gap_table(groups, Path(args.out))
    if args.paired_dataset:
        write_paired_table(groups, Path(args.out), args.paired_dataset)
    if args.published_references:
        from analysis.references import write_reference_table
        write_reference_table(groups, Path(args.out))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
