"""Observation sources: where the observed labels given to the anticipator come from.

`observe(video, t, n_frames)` returns the labels of the first t frames of a video of n_frames
frames. B0, B1, the proposed method and the ablations differ only in the training source and the
mixing probability p; test-time observations are a source too.

Source specs on the command line:
    gt            ground truth
    full:DIR      DIR/<video>.txt labels every frame of the video; observing t frames cuts it at t
    prefix:DIR    DIR/obs<alpha>/<video>.txt labels only the first int(alpha * N) frames, produced from
                  those frames alone (the `decoded_path` layout of the original code); test time only
    cuts:DIR      DIR/<video>.npz holds, under key str(t), labels for the first t frames produced from
                  those frames alone, for every training cut t (`examples.cut_points`); training only
    corrupt:FILE  calibrated random segment corruption; training-only profile JSON
    smooth:N:SPEC merge observed segments shorter than N frames (B2); wraps another source
"""

from pathlib import Path

import numpy as np

from .protocol import observed_frames
from .data import to_segments


def smooth_segments(frames, min_frames):
    """Merge short segments into their longer neighbour, preserving frame alignment."""
    if min_frames < 1:
        raise ValueError("smoothing minimum duration must be positive")
    labels, lengths = to_segments(frames)
    labels, lengths = labels.tolist(), lengths.tolist()
    while len(labels) > 1 and min(lengths) < min_frames:
        i = int(np.argmin(lengths))
        neighbour = 1 if i == 0 else i - 1 if i == len(labels) - 1 else (
            i - 1 if lengths[i - 1] >= lengths[i + 1] else i + 1)
        lengths[neighbour] += lengths[i]
        del labels[i], lengths[i]
        # A merge can make equal-labelled neighbours adjacent.
        for j in range(len(labels) - 1, 0, -1):
            if labels[j] == labels[j - 1]:
                lengths[j - 1] += lengths[j]
                del labels[j], lengths[j]
    return np.repeat(labels, lengths).astype(np.int64)


class Smoothed:
    def __init__(self, source, min_frames):
        self.source, self.min_frames = source, min_frames

    def observe(self, video, t, n_frames):
        return smooth_segments(self.source.observe(video, t, n_frames), self.min_frames)


class GroundTruth:
    def __init__(self, dataset):
        self.dataset = dataset

    def observe(self, video, t, n_frames):
        return self.dataset.ground_truth(video)[:t]


class FullVideo:
    def __init__(self, directory, dataset):
        self.directory = Path(directory)
        self.dataset = dataset
        self._labels = {}

    def observe(self, video, t, n_frames):
        if video not in self._labels:
            path = self.directory / f"{video}.txt"
            labels = self.dataset.read_labels(path)
            if len(labels) != n_frames:
                raise ValueError(f"{path}: {len(labels)} frames, ground truth has {n_frames}")
            self._labels[video] = labels
        return self._labels[video][:t]


class Prefix:
    def __init__(self, directory, dataset):
        self.directory = Path(directory)
        self.dataset = dataset
        self.folders = {float(d.name[3:]): d for d in self.directory.glob("obs*") if d.is_dir()}
        if not self.folders:
            raise ValueError(f"{directory}: no obs<alpha> folders")

    def observe(self, video, t, n_frames):
        alphas = [a for a in sorted(self.folders) if observed_frames(n_frames, a) == t]
        if not alphas:
            raise ValueError(
                f"{self.directory}: no {t}-frame prefix of {video}; a prefix source only covers "
                f"the observation fractions it was produced for ({sorted(self.folders)})")
        path = self.folders[alphas[0]] / f"{video}.txt"
        labels = self.dataset.read_labels(path)
        if len(labels) != t:
            raise ValueError(f"{path}: {len(labels)} frames, expected int(alpha * N) = {t}")
        return labels


class Cuts:
    def __init__(self, directory, dataset):
        self.directory = Path(directory)
        self._video, self._prefixes = None, None
        self.n_classes = dataset.n_classes

    def observe(self, video, t, n_frames):
        if video != self._video:
            with np.load(self.directory / f"{video}.npz") as f:
                self._video, self._prefixes = video, {int(key): f[key] for key in f.files}
        if t not in self._prefixes:
            raise ValueError(f"{self.directory / video}.npz: no {t}-frame prefix; was it exported "
                             "with the same --n-iterations as training?")
        if len(self._prefixes[t]) != t:
            raise ValueError(f"{self.directory / video}.npz: prefix {t} has {len(self._prefixes[t])} frames")
        labels = self._prefixes[t]
        if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer) or np.any((labels < 0) | (labels >= self.n_classes)):
            raise ValueError(f"{self.directory / video}.npz: invalid class ids in prefix {t}")
        return labels.astype(np.int64)


def parse_source(spec, dataset):
    if spec == "gt":
        return GroundTruth(dataset)
    if spec.startswith("smooth:"):
        _, duration, underlying = spec.split(":", 2)
        if int(duration) < 1:
            raise ValueError("smoothing minimum duration must be positive")
        return Smoothed(parse_source(underlying, dataset), int(duration))
    kind, _, directory = spec.partition(":")
    if kind == "corrupt" and directory:
        from .corruption import Corrupted
        return Corrupted(directory, dataset)
    sources = {"full": FullVideo, "prefix": Prefix, "cuts": Cuts}
    if kind in sources and directory:
        return sources[kind](directory, dataset)
    raise ValueError(f"unknown observation source {spec!r}; use gt, full:DIR, prefix:DIR, cuts:DIR, corrupt:FILE or smooth:N:SPEC")


def parse_named_source(arg):
    """Split "NAME=SPEC" into (name, spec); the name labels the source in the results file."""
    if arg == "gt":
        return "gt", "gt"
    name, sep, spec = arg.partition("=")
    if not sep or not name:
        raise ValueError(f"name non-ground-truth sources as NAME=SPEC, e.g. mstcn=prefix:DIR (got {arg!r})")
    if any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-." for c in name) or name in {".", ".."}:
        raise ValueError(f"invalid source name {name!r}")
    return name, spec
