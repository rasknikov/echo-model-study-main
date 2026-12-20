"""
Echo v4 — Lean Holographic Gated Delta Attention (GQA + Conv4 + Output Gate + Triton)
=====================================================================================
Evolução arquitetural do Echo v3 (preservando v2 e v3 congelados em v3.0-canon):

  1. Projeções fundidas + GQA nas chaves complexas (`num_kv_heads = num_heads // 2`):
     reduz ~25-30% dos parâmetros e ativações da atenção sem perder capacidade.
  2. Convolução causal local expandida (`conv_kernel = 4`) com `conv_state` exato
     para inferência streaming O(1).
  3. Output Gate multiplicativo low-rank (`y = y * silu(W_up(W_down(x)))`) antes
     do `out_proj` (estilo Mamba2 / Gated DeltaNet).
  4. Windowed Chunk Streaming (`window_chunks = 8`) + Kernel Triton fundido
     (`echo/model/triton_delta.py`) + AMP-safe mixed precision.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from echo.model.triton_delta import delta_chunk_recurrence


class EchoV4Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 6,
        num_kv_heads: int | None = None,
        permanent_heads: int = 1,
        conv_kernel: int = 4,
        chunk_size: int = 64,
        window_chunks: int = 8,
        memory_efficient: bool = True,
        use_triton: bool = True,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        if num_kv_heads is None:
            num_kv_heads = max(1, num_heads // 2) if num_heads % 2 == 0 else num_heads
        if num_heads % num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        if not (0 <= permanent_heads <= num_heads):
            raise ValueError("permanent_heads must be between 0 and num_heads")
        if chunk_size < 1 or window_chunks < 1:
            raise ValueError("chunk_size and window_chunks must be >= 1")

        self.dim = dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.kv_repeat = num_heads // num_kv_heads
        self.head_dim = dim // num_heads
        self.kv_dim = num_kv_heads * self.head_dim
        self.permanent_heads = permanent_heads
        self.conv_kernel = conv_kernel
        self.chunk_size = chunk_size
        self.window_chunks = window_chunks
        self.memory_efficient = memory_efficient
        self.use_triton = use_triton

        # Causal depthwise conv (k=4) for richer local n-gram binding
        self.local_conv = nn.Conv1d(
            dim, dim, kernel_size=conv_kernel, padding=conv_kernel - 1, groups=dim
        )

        # Fused complex Q and GQA complex K projections + real V
        self.proj_q = nn.Linear(dim, 2 * dim, bias=False)
        self.proj_k = nn.Linear(dim, 2 * self.kv_dim, bias=False)
        self.proj_v = nn.Linear(dim, dim, bias=False)

        # Fused selective retention (gamma_t) & write (beta_t) gates
        self.proj_gates = nn.Linear(dim, 2 * num_heads, bias=True)
        with torch.no_grad():
            self.proj_gates.bias[:num_heads].fill_(2.5)
            self.proj_gates.bias[num_heads:].zero_()

        # Low-rank multiplicative output gate (Mamba2 / Gated DeltaNet style)
        gate_rank = max(32, ((dim // 4 + 15) // 16) * 16)
        self.o_gate_down = nn.Linear(dim, gate_rank, bias=False)
        self.o_gate_up = nn.Linear(gate_rank, dim, bias=False)

        self.out_proj = nn.Linear(dim, dim, bias=False)

    def _forward_recurrent(
        self,
        k_re: torch.Tensor,
        k_im: torch.Tensor,
        q_re: torch.Tensor,
        q_im: torch.Tensor,
        v: torch.Tensor,
        gamma: torch.Tensor,
        beta: torch.Tensor,
        S_re: torch.Tensor,
        S_im: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        orig_dtype = v.dtype
        B, T, H, d = v.shape

        with torch.amp.autocast(device_type=v.device.type, enabled=False):
            k_re, k_im = k_re.float(), k_im.float()
            q_re, q_im = q_re.float(), q_im.float()
            v = v.float()
            gamma_e = gamma.float().view(B, T, H, 1, 1)
            beta_e = beta.float().view(B, T, H, 1)
            S_re, S_im = S_re.float(), S_im.float()

            outs = []
            for t in range(T):
                kr, ki = k_re[:, t], k_im[:, t]
                qr, qi = q_re[:, t], q_im[:, t]
                vt = v[:, t]
                gt = gamma_e[:, t]
                bt = beta_e[:, t]

                v_old = torch.einsum("bhd,bhde->bhe", kr, S_re) + torch.einsum("bhd,bhde->bhe", ki, S_im)
                delta = bt * (vt - v_old)
                S_re = gt * S_re + torch.einsum("bhd,bhe->bhde", kr, delta)
                S_im = gt * S_im + torch.einsum("bhd,bhe->bhde", ki, delta)
                yt = torch.einsum("bhd,bhde->bhe", qr, S_re) + torch.einsum("bhd,bhde->bhe", qi, S_im)
                outs.append(yt)

            y = torch.stack(outs, dim=1).reshape(B, T, H * d)

        return y.to(orig_dtype), (S_re.to(orig_dtype), S_im.to(orig_dtype))

    def _forward_chunkwise(
        self,
        k_re: torch.Tensor,
        k_im: torch.Tensor,
        q_re: torch.Tensor,
        q_im: torch.Tensor,
        v: torch.Tensor,
        gamma: torch.Tensor,
        beta: torch.Tensor,
        S_re: torch.Tensor,
        S_im: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        orig_dtype = v.dtype
        B, T, H, d = v.shape
        C = self.chunk_size if T >= self.chunk_size else T
        pad_len = (C - (T % C)) % C

        K = torch.cat([k_re, k_im], dim=-1).transpose(1, 2)  # (B, H, T, 2d)
        Q = torch.cat([q_re, q_im], dim=-1).transpose(1, 2)  # (B, H, T, 2d)
        V = v.transpose(1, 2)                                # (B, H, T, d)

        if pad_len > 0:
            K = F.pad(K, (0, 0, 0, pad_len))
            Q = F.pad(Q, (0, 0, 0, pad_len))
            V = F.pad(V, (0, 0, 0, pad_len))

        T_pad = T + pad_len
        N = T_pad // C

        K = K.reshape(B, H, N, C, 2 * d)
        Q = Q.reshape(B, H, N, C, 2 * d)
        V = V.reshape(B, H, N, C, d)

        # Tensor Core GEMMs in orig_dtype
        KK = torch.matmul(K, K.transpose(-1, -2))
        QK = torch.matmul(Q, K.transpose(-1, -2))

        with torch.amp.autocast(device_type=v.device.type, enabled=False):
            g = gamma.float().transpose(1, 2)
            b = beta.float().transpose(1, 2)
            if pad_len > 0:
                g = F.pad(g, (0, pad_len), value=1.0)
                b = F.pad(b, (0, pad_len), value=0.0)
            g = g.reshape(B, H, N, C)
            b = b.reshape(B, H, N, C)

            log_g = torch.log(g.clamp(min=1e-7))
            cs = torch.cumsum(log_g, dim=-1)
            cs_prev = F.pad(cs[..., :-1], (1, 0), value=0.0)
            G = torch.exp(cs)
            G_prev = torch.exp(cs_prev)

            tril_strict = torch.tril(
                torch.ones(C, C, device=K.device, dtype=torch.bool), diagonal=-1
            )
            diff_A = cs_prev.unsqueeze(-1) - cs.unsqueeze(-2)
            decay_A = torch.exp(diff_A.masked_fill(~tril_strict, 0.0)).masked_fill(~tril_strict, 0.0)
            del diff_A, tril_strict
            L = torch.eye(C, device=K.device, dtype=torch.float32) + (
                b.unsqueeze(-1) * decay_A * KK.float()
            )
            del decay_A, KK

            rhs = torch.cat(
                [b.unsqueeze(-1) * V.float(), (b * G_prev).unsqueeze(-1) * K.float()], dim=-1
            )
            del V, b, G_prev
            sol = torch.linalg.solve_triangular(L, rhs, upper=False, unitriangular=True)
            del L, rhs
            U_f, W_f = sol.split([d, 2 * d], dim=-1)
            U = U_f.to(orig_dtype)
            W = W_f.to(orig_dtype)
            del sol, U_f, W_f

            tril_incl = torch.tril(
                torch.ones(C, C, device=K.device, dtype=torch.bool), diagonal=0
            )
            diff_M = cs.unsqueeze(-1) - cs.unsqueeze(-2)
            decay_M = torch.exp(diff_M.masked_fill(~tril_incl, 0.0)).masked_fill(~tril_incl, 0.0)
            del diff_M, tril_incl
            M = (decay_M * QK.float()).to(orig_dtype)
            del decay_M, QK

            GQ = (G.unsqueeze(-1) * Q.float()).to(orig_dtype)
            del Q

            d_end = torch.exp(cs[..., -1:] - cs)
            K_end = (d_end.unsqueeze(-1) * K.float()).transpose(-1, -2).to(orig_dtype)
            G_end = G[..., -1]
            del cs, cs_prev, d_end, G, K

            S0 = torch.cat([S_re.float(), S_im.float()], dim=2)
            Y, S = delta_chunk_recurrence(
                U, W, GQ, M, K_end, G_end, S0, use_triton=self.use_triton
            )

            y = Y.reshape(B, H, T_pad, d)[:, :, :T, :].transpose(1, 2).reshape(B, T, H * d)
            S_re_out, S_im_out = S.split(d, dim=2)

        return y.to(orig_dtype), (S_re_out.to(orig_dtype), S_im_out.to(orig_dtype))

    def _forward_core(
        self,
        x: torch.Tensor,
        S_re: torch.Tensor,
        S_im: torch.Tensor,
        conv_state: torch.Tensor | None,
        use_chunkwise: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        B, T, D = x.shape

        # Causal depthwise conv (k=4) with exact streaming conv_state
        x_t = x.transpose(1, 2)
        if self.conv_kernel > 1:
            pad_k = self.conv_kernel - 1
            if conv_state is None:
                x_padded = F.pad(x_t, (pad_k, 0))
            else:
                x_padded = torch.cat([conv_state, x_t], dim=-1)
            new_conv_state = x_padded[:, :, -pad_k:].contiguous()
            xc = F.conv1d(
                x_padded,
                self.local_conv.weight,
                self.local_conv.bias,
                padding=0,
                groups=self.dim,
            ).transpose(1, 2)
        else:
            new_conv_state = None
            xc = self.local_conv(x_t).transpose(1, 2)
        xc = F.silu(xc)

        # Fused Q and GQA K projections
        q_re, q_im = self.proj_q(xc).chunk(2, dim=-1)
        q_re = q_re.view(B, T, self.num_heads, self.head_dim)
        q_im = q_im.view(B, T, self.num_heads, self.head_dim)

        k_re, k_im = self.proj_k(xc).chunk(2, dim=-1)
        k_re = k_re.view(B, T, self.num_kv_heads, self.head_dim)
        k_im = k_im.view(B, T, self.num_kv_heads, self.head_dim)

        # Unit L2 normalization on complex K (before GQA repeat!) & Q
        k_norm = torch.sqrt((k_re ** 2 + k_im ** 2).sum(dim=-1, keepdim=True) + 1e-6)
        k_re, k_im = k_re / k_norm, k_im / k_norm
        if self.kv_repeat > 1:
            k_re = k_re.repeat_interleave(self.kv_repeat, dim=2)
            k_im = k_im.repeat_interleave(self.kv_repeat, dim=2)

        q_norm = torch.sqrt((q_re ** 2 + q_im ** 2).sum(dim=-1, keepdim=True) + 1e-6)
        q_re, q_im = q_re / q_norm, q_im / q_norm

        v = self.proj_v(x).view(B, T, self.num_heads, self.head_dim)

        gates = torch.sigmoid(self.proj_gates(x))
        gamma, beta = gates[..., : self.num_heads], gates[..., self.num_heads :]
        if self.permanent_heads > 0:
            perm_ones = torch.ones(B, T, self.permanent_heads, device=x.device, dtype=x.dtype)
            if self.permanent_heads < self.num_heads:
                gamma = torch.cat([perm_ones, gamma[:, :, self.permanent_heads :]], dim=-1)
            else:
                gamma = perm_ones

        if use_chunkwise:
            y, (S_re_out, S_im_out) = self._forward_chunkwise(
                k_re, k_im, q_re, q_im, v, gamma, beta, S_re, S_im
            )
        else:
            y, (S_re_out, S_im_out) = self._forward_recurrent(
                k_re, k_im, q_re, q_im, v, gamma, beta, S_re, S_im
            )

        # Multiplicative output gate before out_proj
        o_gate = F.silu(self.o_gate_up(self.o_gate_down(x)))
        out = self.out_proj(y * o_gate)
        return out, S_re_out, S_im_out, new_conv_state

    def _forward_core_out_only(
        self,
        x: torch.Tensor,
        S_re: torch.Tensor,
        S_im: torch.Tensor,
        conv_state: torch.Tensor | None,
    ) -> torch.Tensor:
        out, _, _, _ = self._forward_core(x, S_re, S_im, conv_state, True)
        return out

    def forward(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, ...] | None = None,
        return_state: bool = False,
        use_chunkwise: bool | None = None,
    ):
        B, T, D = x.shape

        conv_state: torch.Tensor | None = None
        if state is None:
            S_re = x.new_zeros(B, self.num_heads, self.head_dim, self.head_dim)
            S_im = x.new_zeros(B, self.num_heads, self.head_dim, self.head_dim)
        elif len(state) == 2:
            S_re, S_im = state
        elif len(state) == 3:
            S_re, S_im, conv_state = state
        else:
            raise ValueError(f"Expected state tuple of length 2 or 3, got {len(state)}")

        if use_chunkwise is None:
            use_chunkwise = T > 2

        use_ckpt = (
            self.memory_efficient
            and self.training
            and torch.is_grad_enabled()
            and use_chunkwise
        )

        win_len = self.window_chunks * self.chunk_size
        if self.memory_efficient and use_chunkwise and T > win_len:
            outs = []
            cur_s_re, cur_s_im, cur_conv = S_re, S_im, conv_state
            for start in range(0, T, win_len):
                x_w = x[:, start : start + win_len, :]
                if use_ckpt:
                    out_w, cur_s_re, cur_s_im, cur_conv = grad_checkpoint(
                        self._forward_core,
                        x_w,
                        cur_s_re,
                        cur_s_im,
                        cur_conv,
                        True,
                        use_reentrant=False,
                    )
                else:
                    out_w, cur_s_re, cur_s_im, cur_conv = self._forward_core(
                        x_w, cur_s_re, cur_s_im, cur_conv, True
                    )
                outs.append(out_w)
            out = torch.cat(outs, dim=1)
            if return_state:
                return out, (cur_s_re, cur_s_im, cur_conv)
            return out

        if use_ckpt and not return_state:
            return grad_checkpoint(
                self._forward_core_out_only,
                x,
                S_re,
                S_im,
                conv_state,
                use_reentrant=False,
            )

        if use_ckpt and return_state:
            out, S_re_out, S_im_out, new_conv_state = grad_checkpoint(
                self._forward_core,
                x,
                S_re,
                S_im,
                conv_state,
                True,
                use_reentrant=False,
            )
            return out, (S_re_out, S_im_out, new_conv_state)

        out, S_re_out, S_im_out, new_conv_state = self._forward_core(
            x, S_re, S_im, conv_state, use_chunkwise
        )
        if return_state:
            return out, (S_re_out, S_im_out, new_conv_state)
        return out
