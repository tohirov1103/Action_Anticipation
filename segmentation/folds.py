"""Subject-disjoint folds inside each official training split.

    python -m segmentation.folds --dataset breakfast

writes folds/<dataset>/split<k>/:
    fold<j>.bundle                videos of fold j
    train_without_fold<j>.bundle  the rest of the training split (what fold j's segmenter trains on)
    folds.json                    subjects per fold and the tuning fold

The fold segmenter trained without fold j labels fold j, so every training video gets labels from
a segmenter that never saw it or anyone else filmed in the same session.
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from anticipation.data import Dataset, read_bundle

SUBJECT_OF = {
    "breakfast": lambda video: video.split("_")[0],  # P03_cam01_P03_cereals -> P03
    "50salads": lambda video: video.split("-")[1],   # rgb-01-2 -> 01
}


def group_by_subject(videos, subject_of):
    groups = defaultdict(list)
    for video in videos:
        groups[subject_of(video)].append(video)
    return groups


def make_folds(videos, subject_of, k, seed):
    """Subjects per fold, balancing the number of videos: largest subjects first, each to the
    currently smallest fold. The seed only breaks ties between subjects of equal size."""
    groups = group_by_subject(videos, subject_of)
    if not 2 <= k <= len(groups):
        raise ValueError(f"k must be between 2 and the number of training subjects ({len(groups)})")
    subjects = sorted(groups)
    random.Random(seed).shuffle(subjects)
    subjects.sort(key=lambda s: -len(groups[s]))
    folds, sizes = [[] for _ in range(k)], [0] * k
    for subject in subjects:
        j = min(range(k), key=lambda j: (sizes[j], j))
        folds[j].append(subject)
        sizes[j] += len(groups[subject])
    return [sorted(fold) for fold in folds]


def check_folds(train_videos, test_videos, fold_videos, subject_of):
    """Leakage problems, empty if none: folds must partition the training split and no subject may
    appear in two folds or in both training and test."""
    problems = []
    flat = [v for fold in fold_videos for v in fold]
    if sorted(flat) != sorted(train_videos):
        problems.append("folds do not partition the training split")
    fold_subjects = [{subject_of(v) for v in fold} for fold in fold_videos]
    for a in range(len(fold_subjects)):
        for b in range(a + 1, len(fold_subjects)):
            if fold_subjects[a] & fold_subjects[b]:
                problems.append(f"folds {a} and {b} share subjects {sorted(fold_subjects[a] & fold_subjects[b])}")
    shared = {subject_of(v) for v in train_videos} & {subject_of(v) for v in test_videos}
    if shared:
        problems.append(f"training and test split share subjects {sorted(shared)}")
    return problems


def write_bundle(path, videos):
    path.write_text("".join(f"{video}.txt\n" for video in sorted(videos)))


def write_partition(out, train, test, subject_of, k, seed, tune_fold=None):
    subjects = make_folds(train, subject_of, k, seed)
    groups = group_by_subject(train, subject_of)
    fold_videos = [[v for s in fold for v in groups[s]] for fold in subjects]
    problems = check_folds(train, test, fold_videos, subject_of)
    if problems:
        raise ValueError("; ".join(problems))
    out.mkdir(parents=True, exist_ok=True)
    write_bundle(out / "train.bundle", train)
    write_bundle(out / "test.bundle", test)
    for j, videos in enumerate(fold_videos):
        write_bundle(out / f"fold{j}.bundle", videos)
        write_bundle(out / f"train_without_fold{j}.bundle", sorted(set(train) - set(videos)))
    (out / "folds.json").write_text(json.dumps({
        "k": k, "seed": seed, "tune_fold": tune_fold,
        "subjects": subjects, "n_videos": [len(v) for v in fold_videos],
    }, indent=2))
    return fold_videos


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--dataset", required=True, choices=sorted(SUBJECT_OF))
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--tune-fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="folds")
    args = parser.parse_args(argv)
    if not 0 <= args.tune_fold < args.k:
        parser.error("tune-fold must be in [0, k)")

    dataset = Dataset(Path(args.data_root) / args.dataset)
    subject_of = SUBJECT_OF[args.dataset]
    split = 1
    while dataset.bundle(split, "train").exists():
        train_videos = read_bundle(dataset.bundle(split, "train"))
        test_videos = read_bundle(dataset.bundle(split, "test"))
        out = Path(args.out) / args.dataset / f"split{split}"
        fold_videos = write_partition(out, train_videos, test_videos, subject_of, args.k, args.seed, args.tune_fold)
        tuning_test = fold_videos[args.tune_fold]
        tuning_train = sorted(set(train_videos) - set(tuning_test))
        inner_k = min(args.k, len(group_by_subject(tuning_train, subject_of)))
        write_partition(out / "tuning", tuning_train, tuning_test, subject_of, inner_k, args.seed)
        print(f"split {split}: {len(train_videos)} training videos -> folds of "
              f"{[len(v) for v in fold_videos]} videos; isolated tuning folds written; no leakage")
        split += 1


if __name__ == "__main__":
    main()
