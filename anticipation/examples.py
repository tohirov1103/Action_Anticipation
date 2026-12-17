"""Training examples of the RNN anticipator, generated as in `utils/rnn_batch_gen.py` of the
original code.

Each ground-truth segment s_i except the last is cut n_iterations times, at fractions
(k + 0.5) / n_iterations of its length. Each cut gives one example: the input is the segments up
to s_i with s_i cut, and the targets are the label of s_{i+1}, the length of s_{i+1} (cut at the
same fraction, or whole if it is the last segment) and the remaining length of s_i. Lengths are
measured in units of N / len_scale frames.

Targets always come from the ground truth. Given an observation source, every example also gets
that source's labels for the same observed frames, so training can swap them in with probability p.
"""

from dataclasses import dataclass

import numpy as np

from .data import to_segments


@dataclass
class Inputs:
    labels: np.ndarray   # (n, max_seq_len) segment class ids, 0 after seq_len
    lengths: np.ndarray  # (n, max_seq_len) segment lengths in units of N / len_scale, 0 after seq_len
    seq_len: np.ndarray  # (n,) number of segments


@dataclass
class Examples:
    gt: Inputs
    source: Inputs              # equal to gt when no source was given
    target_label: np.ndarray    # (n,) label of the next segment
    target_lengths: np.ndarray  # (n, 2) [next segment length, remaining length of the current one]
    n_source_fallback: int = 0  # examples with nothing observed, where the source falls back to gt

    def __len__(self):
        return len(self.target_label)


def encode_segments(labels, lengths, length_unit, max_seq_len):
    """One padded input row from the last max_seq_len observed segments."""
    labels, lengths = np.asarray(labels)[-max_seq_len:], np.asarray(lengths, dtype=np.float64)[-max_seq_len:]
    row_labels = np.zeros(max_seq_len, dtype=np.int64)
    row_lengths = np.zeros(max_seq_len, dtype=np.float32)
    row_labels[:len(labels)] = labels
    row_lengths[:len(lengths)] = lengths / length_unit
    return row_labels, row_lengths, len(labels)


def _stack(rows):
    labels, lengths, seq_len = zip(*rows)
    return Inputs(np.stack(labels), np.stack(lengths), np.array(seq_len, dtype=np.int64))


def cut_lengths(lengths, n_iterations):
    """For each of the n_iterations passes, the observed part of every segment but the last."""
    return [[int(length * (k + 0.5) / n_iterations) for length in lengths[:-1]] for k in range(n_iterations)]


def cut_points(frames, n_iterations=10):
    """Distinct observed frame counts t > 0 at which `build_examples` cuts a video. A `cuts:`
    observation source must hold segmenter outputs for exactly these prefixes."""
    _, lengths = to_segments(frames)
    starts = np.cumsum(lengths) - lengths
    return sorted({int(starts[i] + cut) for cuts in cut_lengths(lengths, n_iterations)
                   for i, cut in enumerate(cuts)} - {0})


def build_examples(dataset, videos, source=None, len_scale=6.0, n_iterations=10, max_seq_len=25):
    if len_scale <= 0 or n_iterations < 1 or max_seq_len < 1:
        raise ValueError("len_scale, n_iterations and max_seq_len must be positive")
    gt_rows, source_rows, target_label, target_lengths = [], [], [], []
    n_fallback = 0
    for video in videos:
        frames = dataset.ground_truth(video)
        n_frames = len(frames)
        unit = n_frames / len_scale
        labels, lengths = to_segments(frames)
        starts = np.cumsum(lengths) - lengths
        for cuts in cut_lengths(lengths, n_iterations):
            for i, cut in enumerate(cuts):
                gt_rows.append(encode_segments(labels[:i + 1], np.append(lengths[:i], cut), unit, max_seq_len))
                next_length = cuts[i + 1] if i + 1 < len(cuts) else lengths[i + 1]
                target_label.append(labels[i + 1])
                target_lengths.append((next_length / unit, (lengths[i] - cut) / unit))
                if source is None:
                    continue
                t = starts[i] + cut
                if t == 0:
                    source_rows.append(gt_rows[-1])
                    n_fallback += 1
                else:
                    observed = to_segments(source.observe(video, t, n_frames))
                    source_rows.append(encode_segments(*observed, unit, max_seq_len))
    if not gt_rows:
        raise ValueError("no training examples: videos must contain at least two action segments")
    gt = _stack(gt_rows)
    return Examples(
        gt=gt,
        source=_stack(source_rows) if source is not None else gt,
        target_label=np.array(target_label, dtype=np.int64),
        target_lengths=np.array(target_lengths, dtype=np.float32),
        n_source_fallback=n_fallback,
    )
