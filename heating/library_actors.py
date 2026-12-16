"""Small adapters for upstream KAN actors. The libraries perform all spline evaluations."""
import hashlib
from importlib.metadata import version
from pathlib import Path

import torch
from torch import nn


class LibraryActor(nn.Module):
    def __init__(self, arm, seed):
        super().__init__()
        self.library = arm["library"]
        widths, grid, degree = arm["widths"], arm["grid"], arm["degree"]
        if self.library == "pykan":
            from kan import KAN
            if version("pykan") != arm["version"]:
                raise RuntimeError("Unexpected pykan version")
            self.net = KAN(width=list(widths), grid=grid, k=degree, seed=seed, symbolic_enabled=False,
                           save_act=False, auto_save=False, device="cpu")
            for p in self.net.symbolic_fun.parameters():
                p.requires_grad_(False)
            with torch.no_grad():
                self.net.act_fun[-1].scale_base.zero_()
                self.net.act_fun[-1].scale_sp.zero_()
        elif self.library == "efficient-kan":
            from efficient_kan import KAN
            from efficient_kan import kan
            if hashlib.sha256(Path(kan.__file__).read_bytes()).hexdigest() != arm["module_sha256"]:
                raise RuntimeError("Unexpected efficient-kan source")
            self.net = KAN(layers_hidden=widths, grid_size=grid, spline_order=degree)
            with torch.no_grad():
                self.net.layers[-1].base_weight.zero_()
                self.net.layers[-1].spline_weight.zero_()
        else:
            raise ValueError(f"Unknown library {self.library}")
        self.bias = nn.Parameter(torch.tensor(-0.45))

    def forward(self, x):
        return self.net(x).squeeze(-1) + self.bias
