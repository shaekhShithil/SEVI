"""Uncertainty as distance to the training data. An addition to the paper, chosen with `esc.uncertainty=distance`.

The evidential loss only sees training data, so nothing teaches the critic to be unsure about what it has never seen.
This measures it directly: how far is a state and action from the nearest training steps, in the critic's own features?
"""

import torch
import torch.nn as nn


class DataSupport(nn.Module):
    def __init__(self, features, dim=64, neighbours=5):
        """`features` (N, D): the critic's features of N training steps."""
        super().__init__()
        self.neighbours = neighbours
        mean = features.mean(0)
        _, scale, axes = torch.pca_lowrank(features - mean, q=min(dim, *features.shape), niter=4)
        self.register_buffer("mean", mean)
        self.register_buffer("axes", axes / (scale / len(features) ** 0.5 + 1e-3))  # Every direction counts the same.
        self.register_buffer("bank", (features - mean) @ self.axes)
        self.register_buffer("unit", torch.ones((), device=features.device))
        spare = max(1, len(features) // 8)  # Typical distance between training steps: 1 means "as usual".
        self.unit = self._nearest(self.bank[:spare], self.bank[spare:]).median()

    def _nearest(self, x, bank):
        k = min(self.neighbours, len(bank))
        return torch.cat([torch.cdist(part, bank).topk(k, largest=False).values.mean(1) for part in x.split(512)])

    @torch.no_grad()
    def forward(self, features):
        return self._nearest((features - self.mean) @ self.axes, self.bank) / self.unit

    @classmethod
    def from_state(cls, state, neighbours=5):
        new = cls.__new__(cls)
        nn.Module.__init__(new)
        new.neighbours = neighbours
        for name, value in state.items():
            new.register_buffer(name, value)
        return new
