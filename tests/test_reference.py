"""Checks against the original code (github.com/yabufarha/anticipating-activities).

The `original_*` functions are Python 3 transcriptions of the original Python 2 code, kept as
close to it as possible.
"""

import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from anticipation.data import to_segments
from anticipation.examples import build_examples
from anticipation.evaluate import evaluate
from anticipation.inference import anticipate
from anticipation.protocol import ALPHAS, BETAS, class_counts, evaluation_window, mean_over_classes
from anticipation.sources import GroundTruth

N_CLASSES = 5
ACTIONS_DICT = {f"a{i}": i for i in range(N_CLASSES)}
NAMES = list(ACTIONS_DICT)


def original_get_label_length_seq(content):
    # utils/helper_functions.py
    label_seq = []
    length_seq = []
    start = 0
    for i in range(len(content)):
        if content[i] != content[start]:
            label_seq.append(content[start])
            length_seq.append(i - start)
            start = i
    label_seq.append(content[start])
    length_seq.append(len(content) - start)
    return label_seq, length_seq


def original_read_data(videos, n_iterations, max_seq_sz, alpha):
    # utils/rnn_batch_gen.py RNN_batch_generator.read_data, without the final shuffle
    examples = []
    for content in videos:
        label_seq, length_seq = original_get_label_length_seq(content)
        T = (1.0 / alpha) * len(content)
        for itr in range(n_iterations):
            rand_cuts = []
            for i in range(len(label_seq) - 1):
                rand_cuts.append(int(length_seq[i] * float(itr + .5) / n_iterations))
            for i in range(len(rand_cuts)):
                seq_len = i + 1
                p_seq = []
                for j in range(seq_len):
                    p_seq.append(np.zeros((N_CLASSES + 1)))
                    if j == seq_len - 1:
                        p_seq[-1][-1] = rand_cuts[j] / T
                    else:
                        p_seq[-1][-1] = length_seq[j] / T
                    p_seq[-1][ACTIONS_DICT[label_seq[j]]] = 1
                for j in range(max_seq_sz - seq_len):
                    p_seq.append(np.zeros((N_CLASSES + 1)))
                p_tar = np.zeros((N_CLASSES + 2))
                if i != len(rand_cuts) - 1:
                    p_tar[-2] = rand_cuts[i + 1] / T
                else:
                    p_tar[-2] = length_seq[i + 1] / T
                p_tar[-1] = (length_seq[i] - rand_cuts[i]) / T
                p_tar[ACTIONS_DICT[label_seq[i + 1]]] = 1
                examples.append((np.array(p_seq), p_tar))
    return examples


def original_predict(predict_fn, max_seq_sz, pred_len, label_seq, length_seq, T):
    # models/rnn.py ModelRNN.predict
    l = 0
    while l < pred_len:
        p_seq = np.zeros((max_seq_sz, N_CLASSES + 1))
        for i in range(len(label_seq[-max_seq_sz:])):
            p_seq[i][-1] = length_seq[i] / T
            p_seq[i][ACTIONS_DICT[label_seq[i]]] = 1
        result = predict_fn(p_seq)
        if int(result[-1] * T) > 0:
            length_seq[-1] += result[-1] * T
            l = l + int(result[-1] * T)
        if int(result[-2] * T) > 0:
            l = l + int(result[-2] * T)
            label_seq.append(NAMES[np.argmax(result[:-2])])
            length_seq.append(result[-2] * T)
        if int(result[-1] * T) == 0 and int(result[-2] * T) == 0:
            l = l + pred_len
            length_seq[-1] += pred_len
    return label_seq, length_seq


def original_main_predict(predict_fn, content, obs_p, pred_p, alpha=6, max_seq_sz=25):
    # main.py, --model=rnn --input_type=gt
    vid_len = len(content)
    observed_content = content[:int(obs_p * vid_len)]
    T = (1.0 / alpha) * vid_len
    pred_len = int(pred_p * vid_len)
    output_len = pred_len + len(observed_content)
    label_seq, length_seq = original_get_label_length_seq(observed_content)
    label_seq, length_seq = original_predict(predict_fn, max_seq_sz, pred_len, label_seq, length_seq, T)
    recognition = []
    for i in range(len(label_seq)):
        recognition = np.concatenate((recognition, [label_seq[i]] * int(length_seq[i])))
    return list(recognition[:output_len])


def original_eval(pairs, obs_percentage):
    # eval.py, for (ground_truth, recognized) pairs of class-name lists
    n_T = np.zeros(N_CLASSES)
    n_F = np.zeros(N_CLASSES)
    for ground_truth, recognized in pairs:
        last_frame = min(len(recognized), len(ground_truth))
        recognized = recognized[int(obs_percentage * len(ground_truth)):last_frame]
        ground_truth = ground_truth[int(obs_percentage * len(ground_truth)):last_frame]
        for i in range(len(ground_truth)):
            if ground_truth[i] == recognized[i]:
                n_T[NAMES.index(ground_truth[i])] += 1
            else:
                n_F[NAMES.index(ground_truth[i])] += 1
    acc = 0
    n = 0
    for i in range(N_CLASSES):
        if n_T[i] + n_F[i] != 0:
            acc += float(n_T[i]) / (n_T[i] + n_F[i])
            n += 1
    return float(acc) / n


def random_video(rng, n_frames):
    """Frame-wise class ids with random segments of 1-120 frames."""
    frames = []
    while len(frames) < n_frames:
        frames += [int(rng.integers(N_CLASSES))] * int(rng.integers(1, 120))
    return np.array(frames[:n_frames])


class FakeDataset:
    n_classes = N_CLASSES

    def __init__(self, videos):
        self.videos = videos

    def ground_truth(self, video):
        return self.videos[video]


# Stub predictor: next label = last label + 1, lengths depend on the number of segments. The
# values are exact in float32 so that int() truncation matches the float64 original.
NEXT_LENGTH = (0.0, 0.5, 0.25)
REMAINING = (0.0, 0.125)


def stub_outputs(seq_len, last_label):
    logits = np.full(N_CLASSES, -1.0)
    logits[(last_label + 1) % N_CLASSES] = 1.0
    return logits, NEXT_LENGTH[seq_len % 3], REMAINING[seq_len % 2]


class StubModel(nn.Module):
    max_seq_len = 25

    def forward(self, labels, lengths, seq_len):
        n = int(seq_len[0])
        logits, next_length, remaining = stub_outputs(n, int(labels[0, n - 1]))
        return torch.tensor(logits[None]), torch.tensor([[next_length, remaining]], dtype=torch.float32)


def stub_predict_fn(p_seq):
    n = int((p_seq[:, :-1].sum(axis=1) > 0).sum())
    logits, next_length, remaining = stub_outputs(n, int(np.argmax(p_seq[n - 1, :-1])))
    return np.concatenate([logits, [next_length, remaining]])


class ReferenceTest(unittest.TestCase):
    def test_segments(self):
        labels, lengths = to_segments([3, 3, 1, 1, 1, 3])
        np.testing.assert_array_equal(labels, [3, 1, 3])
        np.testing.assert_array_equal(lengths, [2, 3, 1])

    def test_training_examples_match_original(self):
        rng = np.random.default_rng(0)
        videos = {f"v{i}": random_video(rng, int(rng.integers(200, 900))) for i in range(6)}
        ours = build_examples(FakeDataset(videos), list(videos), n_iterations=10, max_seq_len=25)
        reference = original_read_data([[NAMES[c] for c in v] for v in videos.values()], 10, 25, 6.0)

        self.assertEqual(len(ours), len(reference))
        mask = np.arange(25) < ours.gt.seq_len[:, None]
        dense = np.concatenate([np.eye(N_CLASSES)[ours.gt.labels] * mask[..., None],
                                ours.gt.lengths[..., None]], axis=-1)
        np.testing.assert_allclose(dense, np.stack([r[0] for r in reference]), atol=1e-6)
        np.testing.assert_array_equal(ours.target_label, [np.argmax(r[1][:-2]) for r in reference])
        np.testing.assert_allclose(ours.target_lengths, np.stack([r[1][-2:] for r in reference]), atol=1e-6)

    def test_recursive_prediction_matches_original(self):
        rng = np.random.default_rng(1)
        for _ in range(20):
            video = random_video(rng, 600)  # N / 6 = 100 frames per length unit, exact in float32
            content = [NAMES[c] for c in video]
            for alpha in ALPHAS:
                observed = video[:int(alpha * len(video))]
                for beta in BETAS:
                    ours = anticipate(StubModel(), observed, len(video), beta, 6.0, "cpu")
                    reference = original_main_predict(stub_predict_fn, content, alpha, beta)
                    self.assertEqual([NAMES[c] for c in ours], reference[len(observed):])

    def test_moc_matches_original_eval(self):
        rng = np.random.default_rng(2)
        videos = [random_video(rng, int(rng.integers(300, 900))) for _ in range(8)]
        for alpha in ALPHAS:
            for beta in BETAS:
                pairs, correct, total = [], 0, 0
                for gt in videos:
                    start, end = evaluation_window(len(gt), alpha, beta)
                    recognized = gt[:start + int(beta * len(gt))].copy()
                    flip = rng.random(len(recognized)) < 0.4
                    recognized[flip] = rng.integers(N_CLASSES, size=flip.sum())
                    pairs.append(([NAMES[c] for c in gt], [NAMES[c] for c in recognized]))
                    c, t = class_counts(gt[start:end], recognized[start:end], N_CLASSES)
                    correct, total = correct + c, total + t
                self.assertAlmostEqual(mean_over_classes(correct, total), 100 * original_eval(pairs, alpha), places=9)

    def test_shared_forecast_matches_individual_horizons(self):
        rng = np.random.default_rng(12)
        videos = {str(n): random_video(rng, n) for n in (103, 307, 599, 861)}
        dataset = FakeDataset(videos)
        model = StubModel()
        with patch("anticipation.evaluate.anticipate", wraps=anticipate) as decode:
            _, predictions = evaluate(model, dataset, list(videos), GroundTruth(dataset), 6., "cpu")
            self.assertEqual(decode.call_count, len(videos) * len(ALPHAS))
        for video, frames in videos.items():
            for alpha in ALPHAS:
                observed = frames[:int(alpha * len(frames))]
                for beta in BETAS:
                    expected = anticipate(model, observed, len(frames), beta, 6., "cpu")
                    np.testing.assert_array_equal(predictions[f"{video}/obs{alpha}-pred{beta}"], expected)


if __name__ == "__main__":
    unittest.main()
