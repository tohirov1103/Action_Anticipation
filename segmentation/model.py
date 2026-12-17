"""MS-TCN (Abu Farha & Gall, CVPR 2019), ported from `model.py` of github.com/yabufarha/ms-tcn.

Training uses one video per batch as in the original, so there is no padding mask. Module names
match the original, so its checkpoints load directly.
"""

import torch
import torch.nn.functional as F
from torch import nn


class DilatedResidualLayer(nn.Module):
    def __init__(self, dilation, channels):
        super().__init__()
        self.conv_dilated = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.conv_1x1 = nn.Conv1d(channels, channels, 1)
        self.dropout = nn.Dropout()

    def forward(self, x):
        return x + self.dropout(self.conv_1x1(F.relu(self.conv_dilated(x))))


class SingleStageModel(nn.Module):
    def __init__(self, num_layers, num_f_maps, dim, num_classes):
        super().__init__()
        self.conv_1x1 = nn.Conv1d(dim, num_f_maps, 1)
        self.layers = nn.ModuleList(DilatedResidualLayer(2 ** i, num_f_maps) for i in range(num_layers))
        self.conv_out = nn.Conv1d(num_f_maps, num_classes, 1)

    def forward(self, x):
        out = self.conv_1x1(x)
        for layer in self.layers:
            out = layer(out)
        return self.conv_out(out)


class MultiStageModel(nn.Module):
    """Input (1, dim, T) features; output (num_stages, 1, num_classes, T) logits."""

    def __init__(self, num_classes, num_stages=4, num_layers=10, num_f_maps=64, dim=2048):
        super().__init__()
        self.stage1 = SingleStageModel(num_layers, num_f_maps, dim, num_classes)
        self.stages = nn.ModuleList(SingleStageModel(num_layers, num_f_maps, num_classes, num_classes)
                                    for _ in range(num_stages - 1))

    def forward(self, x):
        out = self.stage1(x)
        outputs = [out]
        for stage in self.stages:
            out = stage(F.softmax(out, dim=1))
            outputs.append(out)
        return torch.stack(outputs)


def mstcn_loss(outputs, target, smoothing_weight=0.15):
    """Cross-entropy plus the truncated MSE smoothing loss on frame-to-frame log-probabilities,
    summed over stages."""
    loss = 0
    for logits in outputs:
        loss = loss + F.cross_entropy(logits.transpose(2, 1).reshape(-1, logits.shape[1]), target.view(-1))
        log_probs = F.log_softmax(logits, dim=1)
        diff = F.mse_loss(log_probs[:, :, 1:], log_probs.detach()[:, :, :-1], reduction="none")
        loss = loss + smoothing_weight * torch.mean(torch.clamp(diff, min=0, max=16))
    return loss
