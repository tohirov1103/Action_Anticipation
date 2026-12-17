"""Reading the MS-TCN data release (zenodo.org/record/3625992).

Layout of one dataset folder, e.g. data/breakfast/:
    mapping.txt                              "<id> <class name>" per line
    groundTruth/<video>.txt                  one class name per frame
    splits/{train,test}.split<k>.bundle      one "<video>.txt" per line
"""

from pathlib import Path

import numpy as np


def read_mapping(path):
    """Class names ordered by id."""
    pairs = [line.split() for line in Path(path).read_text().splitlines() if line.strip()]
    names = {int(idx): name for idx, name in pairs}
    if not names or len(names) != len(pairs) or len(set(names.values())) != len(names):
        raise ValueError(f"{path}: mapping must contain unique class ids and names")
    if sorted(names) != list(range(len(names))):
        raise ValueError(f"{path}: class ids are not 0..{len(names) - 1}")
    return [names[i] for i in range(len(names))]


def read_bundle(path):
    """Video ids listed in a split bundle."""
    lines = (line.strip() for line in Path(path).read_text().splitlines())
    videos = [Path(line).stem for line in lines if line and not line.startswith("#")]
    if not videos or len(videos) != len(set(videos)):
        raise ValueError(f"{path}: bundle must contain unique video ids and must not be empty")
    return videos


def read_labels(path, class_ids):
    """Frame-wise class ids from a file with one class name per frame."""
    return np.array([class_ids[name] for name in Path(path).read_text().split()], dtype=np.int64)


def to_segments(frames):
    """Run-length encode frame-wise labels into (segment labels, segment lengths)."""
    frames = np.asarray(frames, dtype=np.int64)
    if len(frames) == 0:
        return frames, np.zeros(0, dtype=np.int64)
    starts = np.concatenate([[0], np.flatnonzero(frames[1:] != frames[:-1]) + 1])
    return frames[starts], np.diff(np.append(starts, len(frames)))


class Dataset:
    """One dataset folder of the release, e.g. data/breakfast."""

    def __init__(self, root):
        self.root = Path(root)
        self.classes = read_mapping(self.root / "mapping.txt")
        self.class_ids = {name: i for i, name in enumerate(self.classes)}
        self._ground_truth = {}

    @property
    def n_classes(self):
        return len(self.classes)

    def bundle(self, split, part):
        """Path of the official `part` ("train" or "test") bundle of a split."""
        return self.root / "splits" / f"{part}.split{split}.bundle"

    def ground_truth(self, video):
        if video not in self._ground_truth:
            self._ground_truth[video] = self.read_labels(self.root / "groundTruth" / f"{video}.txt")
            if not len(self._ground_truth[video]):
                raise ValueError(f"{video}: empty ground truth")
        return self._ground_truth[video]

    def read_labels(self, path):
        return read_labels(path, self.class_ids)
