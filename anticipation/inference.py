import numpy as np
import torch

from .data import to_segments
from .examples import encode_segments
from .protocol import predicted_frames


@torch.no_grad()
def anticipate(model, observed, n_frames, beta, len_scale, device):
    """Frame-wise labels of the int(beta * N) frames that follow `observed`.

    Recursive prediction of `ModelRNN.predict` in the original code: each step extends the last
    segment by the predicted remaining length and appends the predicted next segment, until the
    predicted lengths cover the horizon. If both lengths round to zero frames, the last segment
    is stretched over the rest of the horizon.
    """
    if len(observed) == 0:
        raise ValueError("nothing observed")
    labels, lengths = to_segments(observed)
    labels, lengths = labels.tolist(), lengths.astype(float).tolist()
    unit = n_frames / len_scale
    horizon = predicted_frames(n_frames, beta)
    covered = 0
    model.eval()
    while covered < horizon:
        row_labels, row_lengths, seq_len = encode_segments(labels, lengths, unit, model.max_seq_len)
        logits, out = model(torch.as_tensor(row_labels[None], device=device),
                            torch.as_tensor(row_lengths[None], device=device),
                            torch.as_tensor([seq_len], device=device))
        if not torch.isfinite(logits).all() or not torch.isfinite(out).all() or (out < 0).any():
            raise FloatingPointError("anticipator produced invalid action/duration outputs")
        next_length, remaining = (out[0] * unit).tolist()
        if int(remaining) > 0:
            lengths[-1] += remaining
            covered += int(remaining)
        if int(next_length) > 0:
            covered += int(next_length)
            labels.append(int(logits[0].argmax()))
            lengths.append(next_length)
        if int(remaining) == 0 and int(next_length) == 0:
            covered += horizon
            lengths[-1] += horizon
    frames = np.repeat(labels, [int(length) for length in lengths])
    return frames[len(observed):len(observed) + horizon]
