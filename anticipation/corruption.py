"""B1: segment-level random corruption calibrated on training-only segmentation errors.

python -m anticipation.corruption --dataset 50salads --split 1 \
    --source cuts:labels/50salads/oof_cuts/split1 --out results/profiles/50salads-split1.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .artifacts import file_digest, stable_seed, write_json, source_digest
from .data import Dataset, read_bundle, to_segments
from .examples import cut_points
from .sources import parse_source
from segmentation.metrics import edit_score


def corrupt_segments(frames, n_classes, parameters, rng, *, mode="all"):
    """Shift boundaries, swap whole segments, split segments and merge neighbours."""
    if mode not in {"all", "class", "boundary"}:
        raise ValueError(f"unknown corruption mode {mode!r}")
    frames = np.asarray(frames, dtype=np.int64)
    if not len(frames) or n_classes < 2:
        return frames.copy()
    labels, lengths = to_segments(frames)
    if mode == "class":
        # Exclude both neighbours so a substitution cannot erase a segment boundary.
        changed = labels.copy()
        for i, label in enumerate(labels):
            if rng.random() < parameters.get("swap_probability", 0):
                excluded = {label}
                if i:
                    excluded.add(changed[i - 1])
                if i + 1 < len(labels):
                    excluded.add(labels[i + 1])
                choices = [c for c in range(n_classes) if c not in excluded]
                if choices:
                    changed[i] = rng.choice(choices)
        return np.repeat(changed, lengths)
    boundaries = np.cumsum(lengths)[:-1].astype(float)
    jitter = parameters.get("boundary_scale", 0) * float(np.mean(lengths))
    boundaries = np.sort(np.clip(np.rint(boundaries + rng.normal(0, jitter, len(boundaries))), 0, len(frames))).astype(int)
    if mode == "boundary":
        # Leave at least one frame for every action, including the last one.
        previous = 0
        for i, boundary in enumerate(boundaries):
            previous = max(previous + 1, min(boundary, len(frames) - (len(boundaries) - i)))
            boundaries[i] = previous
        return np.repeat(labels, np.diff(np.r_[0, boundaries, len(frames)]))
    result = np.repeat(labels, np.diff(np.r_[0, boundaries, len(frames)]))
    labels, lengths = to_segments(result)
    pieces = []
    previous = None
    for label, length in zip(labels, lengths):
        label = int(label)
        if previous is not None and rng.random() < parameters.get("merge_probability", 0):
            label = previous
        if rng.random() < parameters.get("swap_probability", 0):
            label = (label + int(rng.integers(1, n_classes))) % n_classes
        n_splits = min(int(rng.poisson(parameters.get("split_rate", 0))), int(length) - 1)
        cuts = np.sort(rng.choice(np.arange(1, length), size=n_splits, replace=False)) if n_splits else []
        durations = np.diff(np.r_[0, cuts, length]).astype(int)
        for j, duration in enumerate(durations):
            part_label = label if j % 2 == 0 else (label + int(rng.integers(1, n_classes))) % n_classes
            pieces.append(np.full(duration, part_label, dtype=np.int64))
            previous = part_label
    return np.concatenate(pieces)


def error_statistics(pairs, n_classes, *, include_edit=False):
    """Pooled frame errors and segment counts; no test data are needed."""
    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    n_gt = n_pred = n_last_wrong = n_pairs = 0
    total_edit = 0.
    for predicted, gt in pairs:
        predicted, gt = np.asarray(predicted), np.asarray(gt)
        if predicted.shape != gt.shape or gt.ndim != 1 or not len(gt):
            raise ValueError("error statistics require nonempty, aligned frame sequences")
        if any(np.any((x < 0) | (x >= n_classes)) for x in (predicted, gt)):
            raise ValueError("invalid class ids in error statistics")
        confusion += np.bincount(gt * n_classes + predicted, minlength=n_classes ** 2).reshape(n_classes, n_classes)
        n_gt += len(to_segments(gt)[0])
        n_pred += len(to_segments(predicted)[0])
        n_last_wrong += int(predicted[-1] != gt[-1])
        n_pairs += 1
        if include_edit:
            total_edit += edit_score(predicted, gt)
    if not n_pairs:
        raise ValueError("no observation pairs to measure")
    result = {"frame_error": float(1 - np.trace(confusion) / confusion.sum()),
            "segment_ratio": n_pred / n_gt, "gt_segments": n_gt, "predicted_segments": n_pred,
            "last_frame_error": n_last_wrong / n_pairs, "n_prefixes": n_pairs,
            "n_frames": int(confusion.sum()), "confusion": confusion.tolist()}
    if include_edit:
        result["mean_edit_score"] = total_edit / n_pairs
    return result


def fit_profile(dataset, videos, source, seed=0, n_iterations=10, max_prefixes=64, candidates=128, mode="all"):
    """Select corruption parameters using only measured errors on the supplied training videos.

    A deterministic subset bounds calibration cost. Both target and achieved statistics and
    tolerances are recorded; approximate matching is never represented as an exact match.
    """
    if mode not in {"all", "boundary", "class"} or max_prefixes < 1 or candidates < 1:
        raise ValueError("invalid corruption calibration options")
    observations = [(v, t) for v in videos for t in cut_points(dataset.ground_truth(v), n_iterations)]
    if not observations:
        raise ValueError("no training prefixes available for calibration")
    rng = np.random.default_rng(seed)
    indexes = sorted(rng.choice(len(observations), min(max_prefixes, len(observations)), replace=False))
    sample = []
    for i in indexes:
        video, t = observations[i]
        gt = dataset.ground_truth(video)
        sample.append((video, t, gt[:t], source.observe(video, t, len(gt))))
    calibration_target = error_statistics(((p, g) for _, _, g, p in sample), dataset.n_classes)
    target = error_statistics(((source.observe(v, t, len(dataset.ground_truth(v))), dataset.ground_truth(v)[:t])
                               for v, t in observations), dataset.n_classes)
    proposals = [{"boundary_scale": 0., "swap_probability": 0., "split_rate": 0., "merge_probability": 0.}]
    for _ in range(candidates):
        proposals.append({
            "boundary_scale": float(rng.uniform(0, 2)),
            "swap_probability": float(rng.uniform(0, min(1., 2 * target["frame_error"] + .1))),
            "split_rate": float(rng.uniform(0, max(.2, 2 * max(0, target["segment_ratio"] - 1)))),
            "merge_probability": float(rng.uniform(0, 1)) if target["segment_ratio"] < 1 else 0.,
        })
    best = None
    for proposal in proposals:
        if mode == "boundary":
            proposal.update(swap_probability=0., split_rate=0., merge_probability=0.)
        elif mode == "class":
            proposal.update(boundary_scale=0., split_rate=0., merge_probability=0.)
        pairs = [(corrupt_segments(g, dataset.n_classes, proposal,
                                  np.random.default_rng(stable_seed(seed, v, t)), mode=mode), g) for v, t, g, _ in sample]
        achieved = error_statistics(pairs, dataset.n_classes)
        objective = 4 * (achieved["frame_error"] - target["frame_error"]) ** 2
        objective += (np.log(achieved["segment_ratio"]) - np.log(target["segment_ratio"])) ** 2
        if best is None or objective < best[0]:
            best = (float(objective), proposal.copy(), achieved)
    achieved_full = error_statistics(((corrupt_segments(dataset.ground_truth(v)[:t], dataset.n_classes, best[1],
                        np.random.default_rng(stable_seed(seed, v, t)), mode=mode), dataset.ground_truth(v)[:t])
                        for v, t in observations), dataset.n_classes)
    return {"schema_version": 1 if mode == "all" else 2, "classes": dataset.classes, "seed": seed, "mode": mode,
            "n_iterations": n_iterations, "fit_videos": sorted(videos), "parameters": best[1],
            "calibration_options": {"max_prefixes": max_prefixes, "candidates": candidates},
            "target": target, "achieved": achieved_full, "objective": best[0],
            "calibration_subset": {"target": calibration_target, "achieved": best[2]},
            "matched": abs(achieved_full["frame_error"] - target["frame_error"]) <= .03 and
                       abs(achieved_full["segment_ratio"] - target["segment_ratio"]) <= .15,
            "tolerances": {"frame_error": .03, "segment_ratio": .15}}


class Corrupted:
    def __init__(self, path, dataset):
        self.profile = json.loads(Path(path).read_text())
        self.dataset = dataset
        if self.profile["classes"] != dataset.classes:
            raise ValueError(f"{path}: corruption profile uses a different class mapping")
        self.fit_videos = set(self.profile["fit_videos"])
        # Version 1 encoded all behaviour in the parameters, including the old ablations.
        version = self.profile.get("schema_version", 1)
        if version not in (1, 2):
            raise ValueError(f"{path}: unsupported corruption profile version {version}")
        self.mode = self.profile["mode"] if version == 2 else "all"

    def observe(self, video, t, n_frames):
        if video not in self.fit_videos:
            raise ValueError(f"{video}: corruption profiles are training-only; video was not in the calibration bundle")
        return corrupt_segments(self.dataset.ground_truth(video)[:t], self.dataset.n_classes,
                                self.profile["parameters"],
                                np.random.default_rng(stable_seed(self.profile["seed"], video, int(t))), mode=self.mode)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", type=int, required=True)
    parser.add_argument("--bundle")
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-iterations", type=int, default=10)
    parser.add_argument("--max-prefixes", type=int, default=64)
    parser.add_argument("--candidates", type=int, default=128)
    parser.add_argument("--mode", choices=["all", "boundary", "class"], default="all")
    args = parser.parse_args(argv)
    dataset = Dataset(Path(args.data_root) / args.dataset)
    bundle = Path(args.bundle or dataset.bundle(args.split, "train"))
    videos = read_bundle(bundle)
    if not set(videos) <= set(read_bundle(dataset.bundle(args.split, "train"))):
        parser.error("calibration bundle must be a subset of the official training split")
    profile = fit_profile(dataset, videos, parse_source(args.source, dataset), args.seed,
                          args.n_iterations, args.max_prefixes, args.candidates, args.mode)
    profile.update(source=args.source, bundle_sha256=file_digest(bundle),
                   mapping_sha256=file_digest(dataset.root / "mapping.txt"),
                   source_sha256=source_digest(args.source, videos))
    write_json(args.out, profile)
    print(json.dumps({k: profile[k] for k in ("parameters", "matched", "objective")}, indent=2))
    if not profile["matched"]:
        if args.mode == "all":
            print("Calibration missed at least one tolerance. Inspect target and achieved statistics.")
        else:
            print("The isolated variant preserves segment count. See its achieved frame error and segment ratio.")


if __name__ == "__main__":
    main()
