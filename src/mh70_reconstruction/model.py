from __future__ import annotations

import torch
from torch import nn


class PressureMLP(nn.Module):
    """Coordinate-conditioned MLP: 8 pressures + AoA + x/c + surface -> pressure."""

    def __init__(self, input_dim: int = 11, hidden_dims: tuple[int, ...] = (128, 128, 64, 32)):
        super().__init__()
        layers: list[nn.Module] = []
        previous = input_dim
        for width in hidden_dims:
            layers.extend([nn.Linear(previous, width), nn.ReLU()])
            previous = width
        layers.append(nn.Linear(previous, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)
