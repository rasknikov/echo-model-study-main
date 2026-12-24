"""
PIP-FFN — Phase Interference Feed-Forward Network (100% Wave-Based Echo FFN)
==========================================================================
Adaptação do Phase Interference Perceptron (PIP / G-PIP) original para atuar
como camada FFN estável em modelos de linguagem profundos (sem perceptron
clássico na camada de expansão):

  Psi(x) = (x @ W_re) + i (x @ W_im)
  E(x)   = |Psi(x)|^2 = re^2 + im^2

Variantes implementadas para ablação controlada:
  - `pip_energy`:   log1p(re^2 + im^2) - tau   (energia de onda estabilizada)
  - `pip_modulus`:  silu(sqrt(re^2 + im^2 + eps) - tau)  (amplitude modulada)
  - `pip_phase`:    pesos puramente de fase theta (W_re = cos(theta), W_im = sin(theta)),
                    zero pesos de magnitude na camada de interferência!
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PIPFFN(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int | None = None,
        variant: str = "pip_modulus",
    ) -> None:
        super().__init__()
        if variant not in ("pip_energy", "pip_modulus", "pip_phase", "pip_sinmod", "pip_silucos", "pip_cosmod"):
            raise ValueError(f"Unknown PIPFFN variant: {variant}")

        self.dim = dim
        self.variant = variant

        if hidden_dim is None:
            # Param-matched to SwiGLU (~8 * dim^2)
            if variant == "pip_phase":
                # Only theta (D x H) + out (H x D) = 2 * D * H -> H = 4 * dim
                hidden_dim = 4 * dim
            else:
                # W_re (D x H) + W_im (D x H) + out (H x D) = 3 * D * H -> H = 8/3 * dim
                hidden_dim = ((int(dim * 8 / 3) + 15) // 16) * 16
        self.hidden_dim = hidden_dim

        if variant == "pip_phase":
            # Pure phase interference weights: theta in [0, 2*pi] (no perceptron linear weights!)
            self.theta = nn.Parameter(torch.empty(dim, hidden_dim))
            nn.init.uniform_(self.theta, 0.0, 2.0 * math.pi)
            self.scale = 1.0 / math.sqrt(dim)
        else:
            # Complex interference projections (equivalent to A * e^{i*theta} in Cartesian form)
            self.w_re = nn.Linear(dim, hidden_dim, bias=False)
            self.w_im = nn.Linear(dim, hidden_dim, bias=False)

        self.tau = nn.Parameter(torch.zeros(hidden_dim))
        self.w_out = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.variant == "pip_phase":
            re = torch.matmul(x, torch.cos(self.theta)) * self.scale
            im = torch.matmul(x, torch.sin(self.theta)) * self.scale
            amp = torch.sqrt(re * re + im * im + 1e-6)
            h = F.silu(amp - self.tau)
        elif self.variant == "pip_energy":
            re = self.w_re(x)
            im = self.w_im(x)
            energy = re * re + im * im
            h = torch.log1p(energy) - self.tau
        elif self.variant == "pip_sinmod":
            # Signed wave phase modulation without squaring: re * sin(im - tau)
            h = self.w_re(x) * torch.sin(self.w_im(x) - self.tau)
        elif self.variant == "pip_cosmod":
            h = self.w_re(x) * torch.cos(self.w_im(x) - self.tau)
        elif self.variant == "pip_silucos":
            h = F.silu(self.w_re(x)) * torch.cos(self.w_im(x) - self.tau)
        else:  # pip_modulus
            re = self.w_re(x)
            im = self.w_im(x)
            amp = torch.sqrt(re * re + im * im + 1e-6)
            h = F.silu(amp - self.tau)

        return self.w_out(h)
