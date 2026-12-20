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
from torch.utils.checkpoint import checkpoint as grad_checkpoint


class EchoV3HolographicDeltaAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        permanent_heads: int = 1,
        conv_kernel: int = 2,
        chunk_size: int = 32,
        memory_efficient: bool = True,
        window_chunks: int = 8,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads!")
        if not (0 <= permanent_heads <= num_heads):
            raise ValueError("permanent_heads must be between 0 and num_heads")
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        if window_chunks < 1:
            raise ValueError("window_chunks must be >= 1")

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.permanent_heads = permanent_heads
        self.conv_kernel = conv_kernel
        self.chunk_size = chunk_size
        self.memory_efficient = memory_efficient
        self.window_chunks = window_chunks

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
            k_re = k_re.float()
            k_im = k_im.float()
            q_re = q_re.float()
            q_im = q_im.float()
            v = v.float()
            gamma_e = gamma.float().view(B, T, H, 1, 1)
            beta_e = beta.float().view(B, T, H, 1)
            S_re = S_re.float()
            S_im = S_im.float()

            outs = []
            for t in range(T):
                kr, ki = k_re[:, t], k_im[:, t]
                qr, qi = q_re[:, t], q_im[:, t]
                vt = v[:, t]
                gt = gamma_e[:, t]
                bt = beta_e[:, t]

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
        """
        Chunkwise Parallel Forward via WY Representation (Mixed-Precision Tensor Core Optimized).
        - Big GEMMs (K@K^T, Q@K^T, W@S, GQ@S, M@delta, K_end@delta) run in `orig_dtype`
          (fp16/bf16 Tensor Cores under AMP) for maximum throughput and 2x lower activation RAM.
        - Numerically sensitive ops (log-cumsum, decays, triangular solve, and state S
          accumulation) run in float32 for exact AMP stability.
        """
        orig_dtype = v.dtype
        B, T, H, d = v.shape
        C = self.chunk_size if T >= self.chunk_size else T
        pad_len = (C - (T % C)) % C

        # Keep K, Q, V in orig_dtype for Tensor Core GEMMs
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
        KK = torch.matmul(K, K.transpose(-1, -2))            # (B, H, N, C, C)
        QK = torch.matmul(Q, K.transpose(-1, -2))            # (B, H, N, C, C)

        with torch.amp.autocast(device_type=v.device.type, enabled=False):
            g = gamma.float().transpose(1, 2)                # (B, H, T)
            b = beta.float().transpose(1, 2)                 # (B, H, T)
            if pad_len > 0:
                g = F.pad(g, (0, pad_len), value=1.0)
                b = F.pad(b, (0, pad_len), value=0.0)
            g = g.reshape(B, H, N, C)
            b = b.reshape(B, H, N, C)

            # Cumulative log-decays in fp32 (all exponents <= 0, overflow-free)
            log_g = torch.log(g.clamp(min=1e-7))
            cs = torch.cumsum(log_g, dim=-1)                 # (B, H, N, C)
            cs_prev = F.pad(cs[..., :-1], (1, 0), value=0.0)
            G = torch.exp(cs)                                # (B, H, N, C)
            G_prev = torch.exp(cs_prev)                      # (B, H, N, C)

            # Strictly lower-triangular WY system in fp32: (I + A) [U, W] = [b*V, b*G_prev*K]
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

            # Intra-chunk output matrix M & inter-chunk transition weights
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

            d_end = torch.exp(cs[..., -1:] - cs)             # (B, H, N, C)
            K_end = (d_end.unsqueeze(-1) * K.float()).transpose(-1, -2).to(orig_dtype)
            G_end = G[..., -1].unsqueeze(-1).unsqueeze(-1)   # (B, H, N, 1, 1) fp32
            del cs, cs_prev, d_end, G, K

            # Inter-chunk recurrence: GEMMs in orig_dtype (Tensor Cores), S accumulated in fp32
            S = torch.cat([S_re.float(), S_im.float()], dim=2)  # (B, H, 2d, d) fp32
            ys = []
            for n in range(N):
                S_c = S.to(orig_dtype)
                delta_n = U[:, :, n] - torch.matmul(W[:, :, n], S_c)
                y_n = torch.matmul(GQ[:, :, n], S_c) + torch.matmul(M[:, :, n], delta_n)
                ys.append(y_n)
                S = G_end[:, :, n] * S + torch.matmul(K_end[:, :, n], delta_n).float()

            y = torch.cat(ys, dim=2)[:, :, :T, :].transpose(1, 2).reshape(B, T, H * d)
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

        # Causal local depthwise conv with exact streaming state support
        x_t = x.transpose(1, 2)  # (B, D, T)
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
        beta = torch.sigmoid(self.proj_beta(x))  # (B, T, H)

        if use_chunkwise:
            y, (S_re_out, S_im_out) = self._forward_chunkwise(
                k_re, k_im, q_re, q_im, v, gamma, beta, S_re, S_im
            )
        else:
            y, (S_re_out, S_im_out) = self._forward_recurrent(
                k_re, k_im, q_re, q_im, v, gamma, beta, S_re, S_im
            )

        out = self.out_proj(y)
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

        # Unpack optional state: (S_re, S_im) or (S_re, S_im, conv_state)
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

        # Windowed Chunk Streaming: cap WY peak memory to `window_chunks` chunks
        # at a time (e.g. 8 * 64 = 512 tokens), keeping attention VRAM O(1) in T
        # during both forward and backward!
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
