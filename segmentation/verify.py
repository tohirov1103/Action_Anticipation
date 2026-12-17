"""Check a dataset of the MS-TCN release against what the proposal assumes.

    python -m segmentation.verify --dataset breakfast

Fails (exit 1) on wrong counts, unknown labels, overlapping splits, or feature files whose
length differs from the ground truth. Missing features are reported but do not fail the check.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from anticipation.data import Dataset, read_bundle, to_segments
from .folds import SUBJECT_OF

EXPECTED = {  # videos, classes, splits
    "breakfast": (1712, 48, 4),
    "50salads": (50, 19, 5),
}


def verify(dataset, name, max_seq_len=25, require_features=False):
    problems = []
    videos = sorted(p.stem for p in (dataset.root / "groundTruth").glob("*.txt"))
    n_splits = sum(1 for k in range(1, 10) if dataset.bundle(k, "train").exists())
    expected = EXPECTED[name]
    found = (len(videos), dataset.n_classes, n_splits)
    print(f"{name}: {found[0]} videos, {found[1]} classes, {found[2]} splits (expected {expected})")
    if found != expected:
        problems.append(f"counts {found} != expected {expected}")

    subject_of = SUBJECT_OF[name]
    for k in range(1, n_splits + 1):
        train, test = read_bundle(dataset.bundle(k, "train")), read_bundle(dataset.bundle(k, "test"))
        shared = {subject_of(v) for v in train} & {subject_of(v) for v in test}
        print(f"  split {k}: {len(train)} train / {len(test)} test videos, "
              f"{len({subject_of(v) for v in train})} / {len({subject_of(v) for v in test})} subjects")
        if sorted(train + test) != videos:
            problems.append(f"split {k}: train + test is not the set of all videos")
        if shared:
            problems.append(f"split {k}: subjects in both train and test: {sorted(shared)}")

    lengths, n_segments = [], []
    for video in videos:
        try:
            frames = dataset.ground_truth(video)
        except KeyError as e:
            problems.append(f"{video}: label {e} not in mapping.txt")
            continue
        lengths.append(len(frames))
        n_segments.append(len(to_segments(frames)[0]))
    if lengths:
        print(f"  frames per video: min {min(lengths)}, median {int(np.median(lengths))}, max {max(lengths)}")
        print(f"  segments per video: median {int(np.median(n_segments))}, max {max(n_segments)}, "
              f"{sum(n > max_seq_len for n in n_segments)} videos with more than {max_seq_len}")

    features = dataset.root / "features"
    present = [v for v in videos if (features / f"{v}.npy").exists()]
    print(f"  features: {len(present)} / {len(videos)} present")
    if require_features and len(present) != len(videos):
        problems.append(f"{len(videos) - len(present)} required feature files missing")
    for video in present:
        shape = np.load(features / f"{video}.npy", mmap_mode="r").shape
        if shape != (2048, len(dataset.ground_truth(video))):
            problems.append(f"{video}: features {shape}, ground truth {len(dataset.ground_truth(video))} frames")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--dataset", required=True, choices=sorted(EXPECTED))
    parser.add_argument("--require-features", action="store_true", help="fail if any feature file is missing")
    args = parser.parse_args(argv)

    problems = verify(Dataset(Path(args.data_root) / args.dataset), args.dataset, require_features=args.require_features)
    for problem in problems:
        print(f"PROBLEM: {problem}")
    print("OK" if not problems else f"{len(problems)} problems")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
