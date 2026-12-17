import torch
import torch.nn.functional as F
from torch import nn


class AnticipationRNN(nn.Module):
    """RNN anticipator of Abu Farha et al. (CVPR 2018), `models/rnn.py` of the original code.

    Each observed segment enters as (one-hot label, length). Rows after seq_len are zero, the GRU
    runs over all max_seq_len positions and the output at the last position is used, as in the
    original. Outputs: logits of the next action, and [next segment length, remaining length of the
    current segment] in units of N / len_scale frames.
    """

    def __init__(self, n_classes, hidden=256, layers=2, max_seq_len=25):
        super().__init__()
        self.n_classes = n_classes
        self.max_seq_len = max_seq_len
        self.fc_in = nn.Linear(n_classes + 1, 128)
        self.gru = nn.GRU(128, hidden, num_layers=layers, batch_first=True)
        self.fc_out = nn.Linear(hidden, 128)
        self.action = nn.Linear(128, n_classes)
        self.length = nn.Linear(128, 2)
        for fc in (self.fc_in, self.fc_out, self.action, self.length):
            nn.init.normal_(fc.weight, std=0.1)
            nn.init.constant_(fc.bias, 0.1)

    def forward(self, labels, lengths, seq_len):
        mask = torch.arange(labels.shape[1], device=labels.device) < seq_len[:, None]
        x = torch.cat([F.one_hot(labels, self.n_classes).float(), lengths.unsqueeze(-1)], dim=-1)
        h, _ = self.gru(F.relu(self.fc_in(x * mask.unsqueeze(-1))))
        h = F.relu(self.fc_out(h[:, -1]))
        return self.action(h), F.relu(self.length(h))
