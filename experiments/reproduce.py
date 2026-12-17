"""Repeat the original 20-epoch B0 baseline on every official split using labels only."""

import argparse
import csv
import fcntl
import subprocess
import sys
from pathlib import Path

from anticipation.evaluate import append_results
from anticipation.protocol import ALPHAS, BETAS
from segmentation.verify import EXPECTED


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=sorted(EXPECTED))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--results", type=Path, default=Path("results/results.csv"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    args = parser.parse_args(argv)
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be unique and nonnegative")

    _, _, split_count = EXPECTED[args.dataset]
    splits = range(1, split_count + 1)
    split_dir = args.data_root / args.dataset / "splits"
    for split in splits:
        for part in ("train", "test"):
            bundle = split_dir / f"{part}.split{split}.bundle"
            if not bundle.is_file():
                parser.error(f"missing official split bundle {bundle}")
    run_root = args.runs_dir / args.dataset
    run_root.mkdir(parents=True, exist_ok=True)
    with (run_root / ".reproduction.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f"A baseline reproduction is already running in {run_root}.\n")
        for seed in args.seeds:
            # Publish each seed in one CSV update so partial runs do not change the split average.
            staged = args.results.parent / "reproduction" / args.dataset / f"seed{seed}.csv"
            for split in splits:
                print(f"{args.dataset} B0, seed {seed}, split {split}", flush=True)
                subprocess.run([sys.executable, "-m", "anticipation.train", "--data-root", str(args.data_root),
                                "--dataset", args.dataset, "--split", str(split), "--seed", str(seed),
                                "--method", "B0", "--epochs", "20", "--train-source", "gt", "--eval-source", "gt",
                                "--runs-dir", str(args.runs_dir), "--results", str(staged),
                                "--device", args.device, "--resume"], check=True)
            with staged.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            expected = {(args.dataset, str(s), f"test.split{s}", "B0", "gt", str(seed), a, b)
                        for s in splits for a in ALPHAS for b in BETAS}
            actual = {(r["dataset"], r["split"], r["eval_set"], r["method"], r["obs_source"], r["seed"],
                       float(r["alpha"]), float(r["beta"])) for r in rows}
            if actual != expected or len(rows) != len(expected) or not all(0 <= float(r["moc"]) <= 100 for r in rows):
                raise ValueError(f"incomplete or invalid baseline scores for seed {seed}")
            append_results(args.results, rows)
            print(f"Saved all splits for seed {seed} to {args.results}", flush=True)


if __name__ == "__main__":
    main()
