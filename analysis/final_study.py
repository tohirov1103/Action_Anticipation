"""Build all-split research outputs from the two official five-seed result directories."""

import csv
import json
from pathlib import Path

from analysis import compare, report, seed_plot, timeline
from anticipation.artifacts import file_digest, require_matching, write_json
from anticipation.data import Dataset, read_bundle
from anticipation.evaluate import RESULT_FIELDS
from anticipation.protocol import ALPHAS, BETAS, mean_over_classes
from experiments.run import COMPARISONS
from segmentation.verify import EXPECTED


METHODS = ("B0", "B1", "B2", "in_sample", "proposed")
SEEDS = list(range(5))
SPLITS = {name: list(range(1, spec[2] + 1)) for name, spec in EXPECTED.items()}
RUNS = Path("runs/replication")
REPLICATION = Path("results/replication")
REMAINING = Path("results/cross-split")


def study_files(dataset, split):
    official = REPLICATION if split == 1 else REMAINING
    tuning = Path("results/benchmark") if split == 1 else REMAINING
    key = Path(dataset) / f"split{split}"
    return (official / "selections" / key.with_suffix(".json"),
            tuning / "profiles" / key / "tuning/corruption.json",
            official / "profiles" / key / "main/corruption.json")


def analysis_inputs():
    files = {root / "results.csv" for root in (REPLICATION, REMAINING)}
    for name, splits in SPLITS.items():
        dataset = Dataset(Path("data") / name)
        files.add(dataset.root / "mapping.txt")
        for split in splits:
            files.update(study_files(name, split))
            bundle = dataset.bundle(split, "test")
            files.update((bundle, dataset.bundle(split, "train")))
            files.update(dataset.root / "groundTruth" / f"{v}.txt" for v in read_bundle(bundle))
            for method in METHODS:
                for seed in SEEDS:
                    directory = RUNS / name / f"split{split}" / method / f"seed{seed}"
                    files.update((directory / "config.json", directory / "model.pt"))
                    for source in ("gt", "mstcn"):
                        archive = directory / "predictions" / f"{source}__{bundle.stem}.npz"
                        files.update((archive, archive.with_suffix(".json")))
    return sorted(files)


def verify_scores(root, partitions, writer):
    """Check the entire requested grid and each rounded window against its prediction archive."""
    groups = report.official_scores(root / "results.csv")
    expected = {(d, m, src, str(seed)) for d in partitions for m in METHODS
                for src in ("gt", "mstcn") for seed in SEEDS}
    if set(groups) != expected:
        raise ValueError(f"{root}: incomplete or unexpected official methods, seeds or observation sources")
    for name, splits in partitions.items():
        dataset = Dataset(Path("data") / name)
        for split in splits:
            bundle = dataset.bundle(split, "test")
            videos = read_bundle(bundle)
            stamp = file_digest(bundle)
            selection, _, profile = study_files(name, split)
            selected = json.loads(selection.read_text())
            require_matching(selected, {"dataset": name, "split": split, "tuning_seeds": [0]}, selection)
            chosen = selected["chosen"]
            inputs = Path("labels") / name
            train_sources = {"B0": "gt", "B2": "gt", "B1": f"corrupt:{profile}",
                             "proposed": f"cuts:{inputs}/oof_cuts/split{split}",
                             "in_sample": f"cuts:{inputs}/in_sample_cuts/split{split}"}
            train_stamp = file_digest(dataset.bundle(split, "train"))
            for method in METHODS:
                predicted = f"prefix:{inputs}/mstcn/split{split}"
                if method == "B2":
                    predicted = f"smooth:{chosen[method]['min_frames']}:{predicted}"
                for seed in SEEDS:
                    directory = RUNS / name / f"split{split}" / method / f"seed{seed}"
                    config = json.loads((directory / "config.json").read_text())
                    require_matching(config, {"phase": "main", "dataset": name, "split": split,
                                     "method": method, "seed": seed, "test_bundle": None,
                                     "test_bundle_sha256": stamp, "epochs": chosen[method]["epochs"],
                                     "p": chosen[method]["p"], "train_source": train_sources[method],
                                     "train_bundle_sha256": train_stamp, "train_bundle": None,
                                     "eval_source": ["gt", f"mstcn={predicted}"]}, directory)
                    for source in ("gt", "mstcn"):
                        grid = groups[name, method, source, str(seed)]
                        if set(grid) != set(map(str, splits)):
                            raise ValueError(f"{root}: unexpected split coverage for {name}/{method}/{seed}")
                        archive = directory / "predictions" / f"{source}__{bundle.stem}.npz"
                        meta = json.loads(archive.with_suffix(".json").read_text())
                        require_matching(meta, {"bundle_sha256": stamp,
                                         "source": "gt" if source == "gt" else predicted}, archive)
                        totals = compare.prediction_counts(dataset, videos, archive).sum(axis=0)
                        for (alpha, beta), counts in zip(((a, b) for a in ALPHAS for b in BETAS), totals):
                            score = grid[str(split)][alpha, beta]
                            if abs(score - mean_over_classes(*counts)) > .000051:
                                raise ValueError(f"{archive}: score differs at {alpha}/{beta}")
                            writer.writerow([name, split, method, source, bundle.stem, seed, alpha, beta, score])
            print(f"Verified the official window scores for {name} split {split}.", flush=True)


def write_calibration(out):
    selected = {name: {} for name in SPLITS}
    with (out / "calibration.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dataset", "split", "phase", "target_frame_error", "simulated_frame_error",
                         "target_segment_ratio", "simulated_segment_ratio", "matched"])
        for name, splits in SPLITS.items():
            for split in splits:
                selection, tuning, main = study_files(name, split)
                record = json.loads(selection.read_text())
                selected[name][split] = record["chosen"]
                for phase, path in (("tuning", tuning), ("main", main)):
                    profile = json.loads(path.read_text())
                    require_matching(profile, {"tolerances": {"frame_error": .03, "segment_ratio": .15}}, path)
                    target, simulated = profile["target"], profile["achieved"]
                    matched = all(abs(target[k] - simulated[k]) <= profile["tolerances"][k]
                                  for k in ("frame_error", "segment_ratio"))
                    require_matching(profile, {"matched": matched}, path)
                    if phase == "tuning":
                        require_matching(record, {"corruption_matched": matched}, selection)
                    writer.writerow([name, split, phase, target["frame_error"], simulated["frame_error"],
                                     target["segment_ratio"], simulated["segment_ratio"], matched])
    write_json(out / "selected-settings.json", selected)


def build_analysis(out):
    scores = out / "results.csv"
    with scores.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(RESULT_FIELDS)
        verify_scores(REPLICATION, {d: [1] for d in SPLITS}, writer)
        verify_scores(REMAINING, {d: splits[1:] for d, splits in SPLITS.items()}, writer)
    write_calibration(out)
    report.main(["--results", str(scores), "--out", str(out), "--published-references"])
    groups = report.official_scores(scores)
    for dataset, splits in SPLITS.items():
        for baseline, method, source in COMPARISONS:
            value = compare.compare_runs("data", RUNS, dataset, baseline, method, source, splits, SEEDS)
            write_json(out / f"{dataset}-{method}-vs-{baseline}-{source}.json", value)
        report.write_paired_table(groups, out, dataset)
        seed_plot.main(["--comparison", str(out / f"{dataset}-proposed-vs-B0-mstcn.json"),
                        "--out", str(out / f"{dataset}-seed-effects.svg")])
        # Fix the demonstration example independently of the observed scores.
        bundle = Dataset(Path("data") / dataset).bundle(1, "test")
        example = sorted(read_bundle(bundle))[0]
        options = ["--dataset", dataset, "--video", example, "--out", str(out / f"{dataset}-demo.svg")]
        for method in ("B0", "proposed"):
            archive = RUNS / dataset / "split1" / method / "seed0/predictions/mstcn__test.split1.npz"
            options += ["--prediction", f"{method}={archive}"]
        timeline.main(options)
