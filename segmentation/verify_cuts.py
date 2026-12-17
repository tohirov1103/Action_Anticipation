"""Verify a prefix-cut export against the split, segmenter checkpoints and ground truth."""

import argparse
import json
from pathlib import Path

import numpy as np

from anticipation.artifacts import file_digest, ground_truth_digest, require_matching, write_json
from anticipation.data import Dataset, read_bundle
from anticipation.examples import cut_points
from anticipation.sources import Cuts
from segmentation.folds import SUBJECT_OF, check_folds
from segmentation.predict import load_model, segment
from segmentation.train import load_video


def inspect_export(dataset, split, phase, kind, directory, folds, device):
    folds = folds / dataset.root.name / f"split{split}"
    train = read_bundle(dataset.bundle(split, "train"))
    test = read_bundle(dataset.bundle(split, "test"))
    if phase == "tuning":
        folds /= "tuning"
        inner_train = read_bundle(folds / "train.bundle")
        inner_test = read_bundle(folds / "test.bundle")
        if not set(inner_train + inner_test) <= set(train):
            raise ValueError("tuning includes videos outside the official training split")
        train, test = inner_train, test + inner_test
    if kind == "oof":
        k = json.loads((folds / "folds.json").read_text())["k"]
        groups = [read_bundle(folds / f"fold{j}.bundle") for j in range(k)]
    else:
        groups = [train]
    problems = check_folds(train, test, groups, SUBJECT_OF[dataset.root.name])
    if problems:
        raise ValueError(", ".join(problems))
    marker = directory / ".done"
    manifest = json.loads(marker.read_text())
    mapping = file_digest(dataset.root / "mapping.txt")
    require_matching(manifest, {"mode": "cuts", "data_root": str(dataset.root.resolve()), "mapping_sha256": mapping,
                                "ground_truth_sha256": ground_truth_digest(dataset, train)}, marker)
    iterations = manifest["n_iterations"]
    if iterations < 1 or len(manifest["jobs"]) != len(groups):
        raise ValueError("invalid cut iteration count or unexpected number of segmenter jobs")
    if {p.stem for p in directory.glob("*.npz")} != set(train):
        raise ValueError("prefix archives do not cover exactly the training videos")
    source = Cuts(directory, dataset)
    verified = []
    for members, job in zip(groups, manifest["jobs"]):
        bundle = Path(job["bundle"])
        model_dir = Path(job["model"])
        require_matching(job, {"bundle_sha256": file_digest(bundle),
                               "model_sha256": file_digest(model_dir / "model.pt")}, marker)
        if sorted(read_bundle(bundle)) != sorted(members):
            raise ValueError(f"{bundle}: export bundle differs from the scheduled fold")
        config = json.loads((model_dir / "config.json").read_text())
        trained_on = read_bundle(config["bundle"])
        expected = sorted(set(train) - set(members)) if kind == "oof" else sorted(train)
        if sorted(trained_on) != expected:
            raise ValueError(f"{model_dir}: segmenter training videos differ from the expected training bundle")
        if (Path(config["data_root"]) / config["dataset"]).resolve() != dataset.root.resolve():
            raise ValueError(f"{model_dir}: segmenter trained on a different dataset")
        fingerprints = {"bundle_sha256": file_digest(config["bundle"]), "mapping_sha256": mapping,
                        "ground_truth_sha256": ground_truth_digest(dataset, trained_on)}
        require_matching(config, {k: v for k, v in fingerprints.items() if k in config}, model_dir)
        model = load_model(model_dir, dataset.n_classes, device).eval()
        replay = None
        count = 0
        for video in sorted(members):
            gt = dataset.ground_truth(video)
            points = cut_points(gt, iterations)
            with np.load(directory / f"{video}.npz", allow_pickle=False) as stored:
                if sorted(stored.files) != sorted(map(str, points)):
                    raise ValueError(f"{video}: saved prefix lengths differ from the training cuts")
            for t in points:
                labels = source.observe(video, t, len(gt))
                if replay is None and t == points[len(points) // 2]:
                    features, _ = load_video(dataset, video)
                    fresh = segment(model, features[:, :t], config["sample_rate"], device)
                    if not np.array_equal(fresh, labels):
                        raise ValueError(f"{video}: checkpoint replay differs at prefix {t}")
                    replay = {"video": video, "frames": t}
            count += len(points)
        if replay is None:
            raise ValueError(f"{bundle}: no positive prefix to replay")
        verified.append({"bundle": str(bundle), "videos": len(members), "prefixes": count, "replay": replay,
                         "model_sha256": job["model_sha256"], "training_inputs_fingerprinted": set(fingerprints) <= config.keys()})
    return {"dataset": dataset.root.name, "split": split, "phase": phase, "kind": kind,
            "export_directory": str(directory), "completion_sha256": file_digest(marker), "n_iterations": iterations,
            "n_videos": len(train), "n_prefixes": sum(job["prefixes"] for job in verified), "jobs": verified}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=sorted(SUBJECT_OF))
    parser.add_argument("--split", type=int, required=True)
    parser.add_argument("--kind", choices=["oof", "in_sample"], required=True)
    parser.add_argument("--phase", choices=["main", "tuning"], default="main")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--folds", type=Path, default=Path("folds"))
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    result = inspect_export(Dataset(args.data_root / args.dataset), args.split, args.phase, args.kind,
                            args.directory, args.folds, args.device)
    write_json(args.out, result)
    print(f"Verified {result['n_prefixes']:,} distinct prefixes across {result['n_videos']} videos.")


if __name__ == "__main__":
    main()
