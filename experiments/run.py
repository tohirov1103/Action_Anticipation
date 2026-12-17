"""Train and tune the complete comparison, with isolated tuning and official-test phases.

python -m experiments.run --dataset 50salads --splits 1 --phase tuning --dry-run
python -m experiments.run --dataset 50salads --splits 1 --phase main
"""

import argparse
import csv
import fcntl
import json
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

from anticipation.artifacts import file_digest, require_matching, write_json
from anticipation.data import Dataset, read_bundle
from anticipation.protocol import ALPHAS, BETAS
from segmentation.folds import SUBJECT_OF


COMPARISONS = [("B0", method, "mstcn") for method in ("B1", "B2", "proposed", "in_sample")]
COMPARISONS += [("B1", "proposed", "mstcn"), ("in_sample", "proposed", "mstcn"), ("B0", "proposed", "gt")]


def tuning_scores(path, dataset, split, seeds):
    with Path(path).open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["dataset"] == dataset and int(r["split"]) == split
                and r["eval_set"] == "test"]
    groups = {}
    for row in rows:
        seed = int(row["seed"])
        if seed in seeds:
            scores = groups.setdefault((row["method"], row["obs_source"]), {})
            scores[seed, float(row["alpha"]), float(row["beta"])] = float(row["moc"])
    expected = {(s, a, b) for s in seeds for a in ALPHAS for b in BETAS}
    return {key: float(np.mean(list(values.values()))) for key, values in groups.items()
            if set(values) == expected and all(np.isfinite(v) for v in values.values())}


def best_baseline(scores, epoch_grid):
    if any((f"B0_e{epoch}", "mstcn") not in scores for epoch in epoch_grid):
        raise ValueError("incomplete tuning results for B0 on predicted observations")
    epoch = max(sorted(epoch_grid), key=lambda e: scores[f"B0_e{e}", "mstcn"])
    return {"epochs": epoch, "p": 1., "validation_moc": scores[f"B0_e{epoch}", "mstcn"]}


def selection_from_results(path, dataset, split, seeds, p_grid, epoch_grid, smooth_grid):
    scores = tuning_scores(path, dataset, split, seeds)
    def score(method, source):
        if (method, source) not in scores:
            raise ValueError(f"incomplete tuning results: {method}/{source}")
        return scores[method, source]
    chosen = {"B0": best_baseline(scores, epoch_grid)}
    # Fix one epoch budget for every method, as required by the proposal's controlled comparison.
    epoch = chosen["B0"]["epochs"]
    for method in ("B1", "proposed"):
        options = []
        for p in sorted(p_grid):
            options.append({"epochs": epoch, "p": p, "validation_moc": score(f"{method}_p{p:g}_e{epoch}", "mstcn")})
        chosen[method] = max(options, key=lambda option: option["validation_moc"])
    choices = [{"epochs": epoch, "p": 1., "min_frames": duration,
                "validation_moc": score(f"B0_e{epoch}", f"smooth{duration}")}
               for duration in sorted(smooth_grid)]
    chosen["B2"] = max(choices, key=lambda option: option["validation_moc"])
    chosen["in_sample"] = {"epochs": epoch, "p": chosen["proposed"]["p"], "inherited_from": "proposed"}
    return chosen


def execute(command, log):
    print(shlex.join(command), flush=True)
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    with Path(log).open("a") as stream:
        stream.write("\n$ " + shlex.join(command) + "\n")
        stream.flush()
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                stream.write(line)
                stream.flush()
            if process.wait():
                raise RuntimeError(f"command failed; see {log}")


def completion_plan(args):
    return Path(args.output) / "plans" / f"{args.dataset}-{args.phase}.json"


def main(argv=None, *, queued=False):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=sorted(SUBJECT_OF))
    parser.add_argument("--splits", nargs="+", type=int, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--phase", choices=["tuning", "main"], default="tuning")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--folds", default="folds")
    parser.add_argument("--models", default="models/mstcn")
    parser.add_argument("--labels", default="labels")
    parser.add_argument("--runs-dir", default="runs/benchmark")
    parser.add_argument("--output", default="results/benchmark")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--regime", choices=["cuts", "full"], default="cuts")
    parser.add_argument("--seg-epochs", type=int, default=50)
    parser.add_argument("--stages", type=int, default=4)
    parser.add_argument("--n-iterations", type=int, default=10)
    parser.add_argument("--epoch-grid", nargs="+", type=int, default=[10, 20])
    parser.add_argument("--p-grid", nargs="+", type=float, default=[.5, 1.])
    parser.add_argument("--smooth-grid", nargs="+", type=int, default=[5, 15, 30])
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--calibration-prefixes", type=int, default=64)
    parser.add_argument("--calibration-candidates", type=int, default=128)
    parser.add_argument("--bootstrap-repeats", type=int, default=2000)
    parser.add_argument("--device", default="cpu", help="set cuda on a GPU host")
    parser.add_argument("--dry-run", action="store_true", help="print commands without creating artifacts or starting training")
    args = parser.parse_args(argv)
    if any(len(x) != len(set(x)) or not x for x in (args.splits, args.seeds, args.epoch_grid, args.p_grid, args.smooth_grid)):
        parser.error("grids, splits and seeds must be nonempty and contain no duplicates")
    if min(args.splits + args.epoch_grid + args.smooth_grid + [args.hidden, args.layers, args.bootstrap_repeats,
            args.seg_epochs, args.stages, args.n_iterations, args.calibration_prefixes, args.calibration_candidates]) < 1 or args.k < 2 or min(args.seeds) < 0 or not all(0 <= p <= 1 for p in args.p_grid):
        parser.error("invalid split, grid or training settings")
    if args.dry_run:
        return run_experiments(args)
    # A CPU pilot and a GPU restart can otherwise both update the same epoch checkpoint.
    lock_dir = Path(args.models) / args.dataset
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / ".experiment.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if not queued:
                parser.exit(1, f"A {args.dataset} experiment is already running under {args.models}.\n")
            print(f"Waiting for the active {args.dataset} experiment under {args.models}.", flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
        # The runner publishes this record only after all training, scoring and reports succeed.
        # Check it under the same lock as its writer, including when attaching to an existing run.
        if queued and completion_plan(args).is_file():
            previous = json.loads(completion_plan(args).read_text())
            settings = dict(previous["arguments"])
            if settings.get("device") in ("cpu", "cuda") and args.device in ("cpu", "cuda"):
                settings["device"] = args.device
            if settings == vars(args):
                print(f"Already completed: {completion_plan(args)}", flush=True)
                return
        run_experiments(args)


def run_experiments(args):
    dataset = Dataset(Path(args.data_root) / args.dataset)
    # Preflight the complete request before starting any expensive operation.
    for split in args.splits:
        all_videos = read_bundle(dataset.bundle(split, "train")) + read_bundle(dataset.bundle(split, "test"))
        missing = [v for v in all_videos if not (dataset.root / "features" / f"{v}.npy").exists()]
        if missing and not args.dry_run:
            raise ValueError(f"{args.dataset}: {len(missing)} feature files missing; download/extract the dataset first")
        if missing:
            print(f"Preflight: {len(missing)} feature files must be supplied before executing split {split}.")
    # Nonstandard segmenters get independent model/label roots automatically.
    models = Path(args.models) if args.stages == 4 else Path(args.models) / f"stages{args.stages}"
    labels = Path(args.labels) if args.stages == 4 else Path(args.labels) / f"stages{args.stages}"
    output = Path(args.output)
    if args.phase == "main" and not args.dry_run:
        missing = [output / "selections" / args.dataset / f"split{s}.json" for s in args.splits
                   if not (output / "selections" / args.dataset / f"split{s}.json").exists()]
        if missing:
            raise ValueError(f"finish isolated tuning before official test runs; missing selections: {missing}")
    python = sys.executable
    commands = []
    def run(module, options):
        command = [python, "-m", module, *map(str, options)]
        commands.append(command)
        if args.dry_run:
            print(shlex.join(command))
        else:
            execute(command, output / "logs" / f"{args.dataset}-{args.phase}.log")
    folds_root = Path(args.folds) / args.dataset
    needed = [folds_root / f"split{s}" / "tuning" / "folds.json" for s in args.splits]
    if any(not p.exists() for p in needed):
        run("segmentation.folds", ["--data-root", args.data_root, "--dataset", args.dataset, "--k", args.k, "--out", args.folds])
    else:
        for split in args.splits:
            meta = json.loads((folds_root / f"split{split}" / "folds.json").read_text())
            require_matching(meta, {"k": args.k, "seed": 0}, str(folds_root / f"split{split}"))
    for split in args.splits:
        fold_dir = folds_root / f"split{split}"
        suffix = Path("tuning") if args.phase == "tuning" else Path(".")
        train_bundle = fold_dir / "tuning" / "train.bundle" if args.phase == "tuning" else dataset.bundle(split, "train")
        test_bundle = fold_dir / "tuning" / "test.bundle" if args.phase == "tuning" else None
        label_root = lambda name: labels / args.dataset / name / f"split{split}" / suffix
        regime_name = "oof_cuts" if args.regime == "cuts" else "oof"
        train_spec = f"{args.regime}:{label_root(regime_name)}"
        test_spec = f"prefix:{label_root('mstcn')}"
        profile = output / "profiles" / args.dataset / f"split{split}" / args.phase / "corruption.json"
        selection_path = output / "selections" / args.dataset / f"split{split}.json"
        identity = {"dataset": args.dataset, "split": split, "regime": args.regime,
                    "stages": args.stages, "seg_epochs": args.seg_epochs, "hidden": args.hidden,
                    "layers": args.layers, "n_iterations": args.n_iterations, "k": args.k,
                    "mapping_sha256": file_digest(dataset.root / "mapping.txt")}
        for name in ("train", "test"):
            bundle = fold_dir / "tuning" / f"{name}.bundle"
            if bundle.exists():
                identity[f"tuning_{name}_sha256"] = file_digest(bundle)
        if args.phase == "main":
            if not selection_path.exists():
                if args.dry_run:
                    print(f"Main phase requires {selection_path}; run tuning first.")
                    continue
                raise ValueError(f"missing {selection_path}; finish isolated tuning before official test runs")
            selection = json.loads(selection_path.read_text())
            require_matching(selection, identity, str(selection_path))
            chosen = selection["chosen"]
        seg_options = ["--data-root", args.data_root, "--dataset", args.dataset, "--split", split,
            "--folds", args.folds, "--models", models, "--labels", labels, "--phase", args.phase,
            "--epochs", args.seg_epochs, "--stages", args.stages, "--n-iterations", args.n_iterations,
            "--regime", args.regime, "--device", args.device]
        result_file = output / ("tuning.csv" if args.phase == "tuning" else "results.csv")

        def train_method(method, source, p, epoch, smoothing=None):
            observation = f"smooth:{smoothing}:{test_spec}" if smoothing else test_spec
            for seed in args.seeds:
                options = ["--data-root", args.data_root, "--dataset", args.dataset, "--split", split,
                    "--method", method, "--seed", seed, "--train-source", source, "--p", p, "--epochs", epoch,
                    "--runs-dir", args.runs_dir, "--results", result_file, "--phase", args.phase,
                    "--hidden", args.hidden, "--layers", args.layers, "--n-iterations", args.n_iterations,
                    "--device", args.device, "--resume", "--eval-source", "gt", "--eval-source", f"mstcn={observation}"]
                if test_bundle:
                    options += ["--train-bundle", train_bundle, "--test-bundle", test_bundle]
                if args.phase == "tuning" and method.startswith("B0_"):
                    for duration in args.smooth_grid:
                        options += ["--eval-source", f"smooth{duration}=smooth:{duration}:{test_spec}"]
                if args.device == "cuda":
                    options.append("--reuse-forecasts")
                run("anticipation.train", options)

        # Both phases can evaluate GT-trained baselines as soon as held-out prefixes exist.
        run("segmentation.run_split", seg_options + ["--full-only"])
        if args.phase == "tuning":
            for epoch in args.epoch_grid:
                train_method(f"B0_e{epoch}", "gt", 1., epoch)
            if args.dry_run:
                print("Showing all conditional epoch budgets; execution uses the one selected on B0 validation.")
                tuning_epochs = args.epoch_grid
            else:
                best = best_baseline(tuning_scores(result_file, args.dataset, split, args.seeds), args.epoch_grid)
                tuning_epochs = [best["epochs"]]
                print(f"Split {split}: B0 validation selected {best['epochs']} epochs for all methods.", flush=True)
        else:
            for method in ("B0", "B2"):
                settings = chosen[method]
                train_method(method, "gt", settings["p"], settings["epochs"], settings.get("min_frames"))

        run("segmentation.run_split", seg_options)
        run("anticipation.corruption", ["--data-root", args.data_root, "--dataset", args.dataset, "--split", split,
            "--bundle", train_bundle, "--source", train_spec, "--out", profile,
            "--n-iterations", args.n_iterations, "--max-prefixes", args.calibration_prefixes,
            "--candidates", args.calibration_candidates])
        errors_dir = output / "errors" / args.dataset / f"split{split}" / args.phase
        for name, source, mode, bundle in (("training-errors", train_spec, "cuts", train_bundle),
                                           ("observation-errors", test_spec, "prefix", test_bundle or dataset.bundle(split, "test"))):
            run("analysis.errors", ["--data-root", args.data_root, "--dataset", args.dataset, "--split", split,
                "--source", source, "--mode", mode, "--bundle", bundle, "--n-iterations", args.n_iterations,
                "--out", errors_dir / f"{name}.json"])
        run("analysis.error_plot", ["--series", "Out-of-fold training", errors_dir / "training-errors.json",
            "--series", "Validation" if args.phase == "tuning" else "Official test", errors_dir / "observation-errors.json",
            "--out", errors_dir / "segmentation-errors.svg"])
        jobs = []
        if args.phase == "tuning":
            for epoch in tuning_epochs:
                for p in args.p_grid:
                    jobs.extend([(f"B1_p{p:g}_e{epoch}", f"corrupt:{profile}", p, epoch, None),
                                 (f"proposed_p{p:g}_e{epoch}", train_spec, p, epoch, None)])
        else:
            for method in ("B1", "proposed", "in_sample"):
                settings = chosen[method]
                spec = {"B1": f"corrupt:{profile}", "proposed": train_spec,
                        "in_sample": f"{args.regime}:{label_root('in_sample_cuts' if args.regime == 'cuts' else 'in_sample')}"}[method]
                jobs.append((method, spec, settings["p"], settings["epochs"], settings.get("min_frames")))
        for job in jobs:
            train_method(*job)
        if args.phase == "tuning" and not args.dry_run:
            chosen = selection_from_results(result_file, args.dataset, split, args.seeds, args.p_grid,
                                             args.epoch_grid, args.smooth_grid)
            calibration = json.loads(profile.read_text())
            write_json(selection_path, identity | {"chosen": chosen, "tuning_seeds": args.seeds,
                "tuning_bundle_sha256": file_digest(test_bundle), "corruption_matched": calibration["matched"],
                "selection_rule": "choose common epochs on B0 validation; select p/windows at that budget; ties prefer shorter epochs, smaller p/window"})
            print(f"Tuning selection written to {selection_path}")
    if args.phase == "main":
        for baseline, method, source in COMPARISONS:
            run("analysis.compare", ["--data-root", args.data_root, "--runs-dir", args.runs_dir,
                "--dataset", args.dataset, "--baseline", baseline, "--method", method, "--source", source,
                "--splits", *args.splits, "--seeds", *args.seeds, "--repeats", args.bootstrap_repeats,
                "--out", output / "analysis" / f"{args.dataset}-{method}-vs-{baseline}-{source}.json"])
        run("analysis.report", ["--results", output / "results.csv", "--out", output / "analysis",
                                "--paired-dataset", args.dataset])
    if not args.dry_run:
        write_json(completion_plan(args), {"arguments": vars(args), "commands": commands})


if __name__ == "__main__":
    main()
