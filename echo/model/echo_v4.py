"""
Echo v4 LLM — Lean Holographic Gated Delta Language Model (RMSNorm + SwiGLU + GQA + Triton)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from echo.model.attention_v4 import EchoV4Attention
from transformer_baseline.model.modern_transformer import ModernTransformerBlock


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_mult: float = 8 / 3) -> None:
        super().__init__()
        hidden = ((int(dim * hidden_mult) + 15) // 16) * 16
        self.w_gate = nn.Linear(dim, hidden, bias=False)
        self.w_up = nn.Linear(dim, hidden, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class EchoV4Block(nn.Module):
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
        self.ln1 = RMSNorm(dim)
        self.attn = EchoV4Attention(
            dim=dim,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            permanent_heads=permanent_heads,
            conv_kernel=conv_kernel,
            chunk_size=chunk_size,
            window_chunks=window_chunks,
            memory_efficient=memory_efficient,
            use_triton=use_triton,
        )
        self.ln2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim)

    def forward(self, x: torch.Tensor, state=None, return_state: bool = False):
        if return_state:
            h, new_state = self.attn(self.ln1(x), state=state, return_state=True)
            x = x + h
            x = x + self.ffn(self.ln2(x))
            return x, new_state
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class EchoV4LLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        dim: int = 384,
        depth: int = 6,
        num_heads: int = 6,
        num_kv_heads: int | None = None,
        permanent_heads: int = 1,
        conv_kernel: int = 4,
        chunk_size: int = 64,
        window_chunks: int = 8,
        memory_efficient: bool = True,
        use_triton: bool = True,
        tie_weights: bool = True,
        hybrid_attn_every: int = 0,
    ) -> None:
        """
        Args:
            hybrid_attn_every: If > 0 (e.g. 6), every N-th layer is a ModernTransformerBlock
                (RoPE + FlashAttention/SDPA) for hybrid Jamba/Qwen3-Next-style recall.
                Default 0 = pure O(n) Echo v4.
        """
        super().__init__()
        self.hybrid_attn_every = hybrid_attn_every
        self.token_emb = nn.Embedding(vocab_size, dim)

        blocks = []
        for idx in range(depth):
            if hybrid_attn_every > 0 and (idx + 1) % hybrid_attn_every == 0:
                blocks.append(ModernTransformerBlock(dim=dim, num_heads=num_heads))
            else:
                blocks.append(
                    EchoV4Block(
                        dim=dim,
                        num_heads=num_heads,
                        num_kv_heads=num_kv_heads,
                        permanent_heads=permanent_heads,
                        conv_kernel=conv_kernel,
                        chunk_size=chunk_size,
                        window_chunks=window_chunks,
                        memory_efficient=memory_efficient,
                        use_triton=use_triton,
                    )
                )
        self.blocks = nn.ModuleList(blocks)
        self.ln_f = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        if tie_weights:
            nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)
            self.lm_head.weight = self.token_emb.weight

    def forward(self, idx: torch.Tensor, states: list | None = None, return_states: bool = False):
        x = self.token_emb(idx)
        new_states = []
        for i, blk in enumerate(self.blocks):
            if isinstance(blk, EchoV4Block):
                st = states[i] if states is not None else None
                if return_states:
                    x, nst = blk(x, state=st, return_state=True)
                    new_states.append(nst)
                else:
                    x = blk(x)
            else:
                x = blk(x)
                if return_states:
                    new_states.append(None)
        logits = self.lm_head(self.ln_f(x))
        if return_states:
            return logits, new_states
        return logits
