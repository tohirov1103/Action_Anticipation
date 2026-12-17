"""Run all official experiments and build the verified analysis and local review package."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from analysis import final_study, manuscript
from anticipation.artifacts import atomic_text, file_digest, write_json
from experiments import cross_split, run


FINAL = Path("results/final")


def source_files():
    files = [Path(name) for name in ("requirements.txt", "pyproject.toml", "experiments/PROTOCOL.md",
                                     "experiments/REPRODUCE.md", "experiments/50salads-gpu.ipynb")]
    for package in ("analysis", "anticipation", "experiments", "segmentation", "tests"):
        files.extend(sorted(Path(package).glob("*.py")))
    return files


def first_splits(device="cpu"):
    for name in final_study.SPLITS:
        selected, _, _ = final_study.study_files(name, 1)
        benchmark = Path("results/benchmark")
        original = benchmark / "selections" / name / "split1.json"
        if not original.is_file():
            run.main(["--dataset", name, "--splits", "1", "--seeds", "0", "--phase", "tuning",
                      "--device", device, "--runs-dir", "runs/benchmark", "--output", str(benchmark)], queued=True)
        if selected.exists():
            if file_digest(selected) != file_digest(original):
                raise ValueError(f"{selected} differs from the split 1 tuning selection at {original}")
        else:
            atomic_text(selected, original.read_text())
    run.main(["--dataset", "50salads", "--splits", "1", "--phase", "main", "--seeds", "0", "1", "2", "3", "4",
              "--device", device, "--runs-dir", str(final_study.RUNS), "--output", str(final_study.REPLICATION)],
             queued=True)


def file_hashes(paths):
    return {str(path): file_digest(path) for path in paths}


def output_hashes(directory):
    return {str(path.relative_to(directory)): file_digest(path) for path in sorted(directory.rglob("*"))
            if path.is_file() and path != directory / "manifest.json"}


def publish_stage(destination, inputs, build):
    """Commit all outputs together, or retain the last completed stage unmodified."""
    inputs = list(inputs)
    hashes = file_hashes(inputs)
    if destination.exists():
        manifest = json.loads((destination / "manifest.json").read_text())
        if manifest != {"inputs": hashes, "outputs": output_hashes(destination)}:
            raise ValueError(f"{destination}: frozen files or inputs changed; preserve this copy and review the changes")
        print(f"Verified completed stage {destination}.", flush=True)
        return
    print(f"Building {destination}.", flush=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        stage = Path(temporary) / "stage"
        stage.mkdir()
        build(stage)
        if file_hashes(inputs) != hashes:
            raise ValueError(f"{destination}: inputs changed while building the stage")
        write_json(stage / "manifest.json", {"inputs": hashes, "outputs": output_hashes(stage)})
        stage.rename(destination)
    print(f"Completed {destination}.", flush=True)


def aggregate_files(analysis):
    """Only include the named aggregate research products in the review ZIP."""
    names = ["results.csv", "summary.csv", "summary.md", "calibration.csv", "selected-settings.json", "observation-gap.csv",
             "observation-gap.md", "reference-comparison.csv", "reference-comparison.md"]
    for dataset in final_study.SPLITS:
        names.extend(f"{dataset}-{suffix}" for suffix in ("paired-comparisons.csv", "paired-comparisons.md",
                                                          "seed-effects.svg"))
        names.extend(f"{dataset}-{method}-vs-{baseline}-{source}.json"
                     for baseline, method, source in run.COMPARISONS)
    return [analysis / name for name in names]


def build_release(analysis, stage):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-t", "."],
                   env=env, check=True)
    manuscript.write_report(analysis, stage)
    archive = stage / "study.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in source_files():
            bundle.write(path, path)
        for path in aggregate_files(analysis):
            bundle.write(path, Path("reference/final/analysis") / path.name)
        bundle.write(stage / "REPORT.md", "reference/final/release/REPORT.md")
    with zipfile.ZipFile(archive) as bundle:
        bad = bundle.testzip()
        if bad:
            raise ValueError(f"{archive}: ZIP integrity check failed for {bad}")


def main(device="cpu"):
    FINAL.mkdir(parents=True, exist_ok=True)
    with (FINAL / ".queue.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("The all-milestone queue is already active.", flush=True)
            return
        print("Checking split 1 selections and official runs.", flush=True)
        first_splits(device)
        cross_split.main(wait=True, device=device)
        analysis = FINAL / "analysis"
        publish_stage(analysis, final_study.analysis_inputs() + source_files(), final_study.build_analysis)
        release_inputs = [analysis / "manifest.json", *aggregate_files(analysis), *source_files()]
        publish_stage(FINAL / "release", release_inputs, lambda stage: build_release(analysis, stage))
        print(f"Ready for team review: {FINAL / 'release/REPORT.md'} and {FINAL / 'release/study.zip'}.", flush=True)


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--take-over", action="store_true", help="hand the active CPU queue over at a saved training checkpoint")
    args = parser.parse_args(argv)
    if args.take_over and args.device != "cuda":
        parser.error("--take-over requires --device cuda")
    if args.device == "cuda":
        import torch
        if not torch.cuda.is_available():
            parser.exit(1, "CUDA is unavailable in this process. Launch the queue from the laptop's GPU-enabled terminal.\n")
        torch.zeros(1, device="cuda").add_(1).item()
        print(f"Full research queue using {torch.cuda.get_device_name(0)}.", flush=True)
    if args.take_over:
        from experiments.handoff import take_over
        FINAL.mkdir(parents=True, exist_ok=True)
        with (FINAL / ".gpu-queue.lock").open("a") as guard:
            try:
                fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("The full GPU queue is already active.", flush=True)
                return
            take_over()
            main(args.device)
    else:
        main(args.device)


if __name__ == "__main__":
    cli()
