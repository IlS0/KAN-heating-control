"""Dense KAN layers with learnable piecewise-linear edges on a fixed grid."""
import torch
from torch import nn


class SplineLayer(nn.Module):
    def __init__(self, inputs, outputs, knots, last):
        super().__init__()
        grid = torch.linspace(-1, 1, knots)
        values = torch.zeros(inputs, knots, outputs)
        if not last:
            slopes = torch.empty(inputs, 1, outputs).uniform_(-inputs**-0.5, inputs**-0.5)
            values = slopes * grid[None, :, None]
        self.values = nn.Parameter(values)
        self.bias = nn.Parameter(torch.full((outputs,), -0.45 if last else 0.0))
        self.register_buffer("features", torch.arange(inputs), persistent=False)

    def forward(self, x):
        last = self.values.shape[1] - 1
        position = (x.clamp(-1, 1) + 1) * (last / 2)
        left = position.long().clamp(max=last - 1)
        low = self.values[self.features, left]
        high = self.values[self.features, left + 1]
        edges = low + (position - left).unsqueeze(-1) * (high - low)
        return self.bias + edges.sum(dim=-2)


class SplineNetwork(nn.Module):
    def __init__(self, widths, knots):
        super().__init__()
        self.layers = nn.ModuleList(
            SplineLayer(i, o, knots, j == len(widths) - 2)
            for j, (i, o) in enumerate(zip(widths, widths[1:]))
        )

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = layer(x).tanh()
        return self.layers[-1](x).squeeze(-1)
