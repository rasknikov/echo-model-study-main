"""
Echo v3 — Holographic Gated Delta Resonance Attention (Complex O(n) / O(1) RAM)
===============================================================================
Evolução direta do MultiFreqResonantAttention (Echo v2) para resolver NIAH / MQAR
em contextos longos mantendo complexidade O(n) em tempo e O(1) em RAM:

  1. Convolução causal local (k=2) para acoplar pares adjacentes (Chave, Valor).
  2. Gating seletivo dependente do token: gamma_t (retenção) e beta_t (escrita),
     com `permanent_heads` cabeças travadas em gamma = 1.0 (memória sem decaimento).
  3. Estado Matricial Holográfico Complexo S_t em C^{H x d x d} atualizado pela
     Regra Delta Complexa:
         v_old = Re(k_t^H S_{t-1})
         S_t   = gamma_t * S_{t-1} + beta_t * k_t (x) (v_t - v_old)
         y_t   = Re(q_t^H S_t)
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class EchoV3HolographicDeltaAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        permanent_heads: int = 1,
        conv_kernel: int = 2,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads!")
        if not (0 <= permanent_heads <= num_heads):
            raise ValueError("permanent_heads must be between 0 and num_heads")

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.permanent_heads = permanent_heads
        self.conv_kernel = conv_kernel

        # Short causal local depthwise conv for binding adjacent (Key, Value) tokens
        self.local_conv = nn.Conv1d(
            dim, dim, kernel_size=conv_kernel, padding=conv_kernel - 1, groups=dim
        )

        # Complex phase keys & queries (unit-norm complex vectors) + real values
        self.proj_k_re = nn.Linear(dim, dim)
        self.proj_k_im = nn.Linear(dim, dim)
        self.proj_q_re = nn.Linear(dim, dim)
        self.proj_q_im = nn.Linear(dim, dim)
        self.proj_v = nn.Linear(dim, dim)

        # Input-dependent selective decay (gamma_t) & write gate (beta_t)
        self.proj_gamma = nn.Linear(dim, num_heads)
        self.proj_beta = nn.Linear(dim, num_heads)
        self.out_proj = nn.Linear(dim, dim)

        # High initial retention bias (~0.92+) so needles survive long haystacks early in training
        nn.init.constant_(self.proj_gamma.bias, 2.5)

    def forward(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_state: bool = False,
    ):
        B, T, D = x.shape

        # Causal local conv
        xc = self.local_conv(x.transpose(1, 2))[:, :, :T].transpose(1, 2)
        xc = F.silu(xc)

        k_re = self.proj_k_re(xc).view(B, T, self.num_heads, self.head_dim)
        k_im = self.proj_k_im(xc).view(B, T, self.num_heads, self.head_dim)
        q_re = self.proj_q_re(xc).view(B, T, self.num_heads, self.head_dim)
        q_im = self.proj_q_im(xc).view(B, T, self.num_heads, self.head_dim)
        v = self.proj_v(x).view(B, T, self.num_heads, self.head_dim)

        # Unit L2 normalization of complex keys & queries guarantees Delta Rule stability
        k_norm = torch.sqrt((k_re ** 2 + k_im ** 2).sum(dim=-1, keepdim=True) + 1e-6)
        k_re, k_im = k_re / k_norm, k_im / k_norm
        q_norm = torch.sqrt((q_re ** 2 + q_im ** 2).sum(dim=-1, keepdim=True) + 1e-6)
        q_re, q_im = q_re / q_norm, q_im / q_norm

        gamma = torch.sigmoid(self.proj_gamma(x))  # (B, T, H)
        if self.permanent_heads > 0:
            # Lock the first `permanent_heads` to gamma = 1.0 (zero-decay holographic memory!)
            perm_ones = torch.ones(B, T, self.permanent_heads, device=x.device, dtype=x.dtype)
            if self.permanent_heads < self.num_heads:
                gamma = torch.cat([perm_ones, gamma[:, :, self.permanent_heads :]], dim=-1)
            else:
                gamma = perm_ones
        gamma = gamma.view(B, T, self.num_heads, 1, 1)
        beta = torch.sigmoid(self.proj_beta(x)).view(B, T, self.num_heads, 1)

        if state is None:
            S_re = x.new_zeros(B, self.num_heads, self.head_dim, self.head_dim)
            S_im = x.new_zeros(B, self.num_heads, self.head_dim, self.head_dim)
        else:
            S_re, S_im = state

        outs = []
        for t in range(T):
            kr, ki = k_re[:, t], k_im[:, t]
            qr, qi = q_re[:, t], q_im[:, t]
            vt = v[:, t]
            gt = gamma[:, t]
            bt = beta[:, t]

            # 1. Read existing memory along key k_t: v_old = Re(k_t^H S)
            v_old = torch.einsum("bhd,bhde->bhe", kr, S_re) + torch.einsum("bhd,bhde->bhe", ki, S_im)
            # 2. Delta error gated by selective write gate beta_t
            delta = bt * (vt - v_old)
            # 3. Gated Delta update on Holographic State S_t (O(1) RAM!)
            S_re = gt * S_re + torch.einsum("bhd,bhe->bhde", kr, delta)
            S_im = gt * S_im + torch.einsum("bhd,bhe->bhde", ki, delta)
            # 4. Resonant readout with query q_t: y_t = Re(q_t^H S_t)
            yt = torch.einsum("bhd,bhde->bhe", qr, S_re) + torch.einsum("bhd,bhde->bhe", qi, S_im)
            outs.append(yt)

        out = self.out_proj(torch.stack(outs, dim=1).reshape(B, T, D))
        if return_state:
            return out, (S_re, S_im)
        return out
