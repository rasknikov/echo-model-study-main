"""
Echo v3 LLM — Holographic Gated Delta Language Model (O(n) tempo / O(1) RAM)
"""

from __future__ import annotations
import torch
import torch.nn as nn
from echo.model.attention_v3 import EchoV3HolographicDeltaAttention


class EchoV3Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        permanent_heads: int = 1,
        mlp_mult: int = 4,
        chunk_size: int = 32,
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = EchoV3HolographicDeltaAttention(
            dim=dim,
            num_heads=num_heads,
            permanent_heads=permanent_heads,
            chunk_size=chunk_size,
        )
        self.ln2 = nn.LayerNorm(dim)
        self.ffwd = nn.Sequential(
            nn.Linear(dim, mlp_mult * dim),
            nn.GELU(),
            nn.Linear(mlp_mult * dim, dim),
        )

    def forward(self, x: torch.Tensor, state=None, return_state: bool = False):
        if return_state:
            h, new_state = self.attn(self.ln1(x), state=state, return_state=True)
            x = x + h
            x = x + self.ffwd(self.ln2(x))
            return x, new_state
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class EchoV3LLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        dim: int = 128,
        depth: int = 4,
        num_heads: int = 4,
        permanent_heads: int = 1,
        mlp_mult: int = 4,
        chunk_size: int = 32,
        tie_weights: bool = False,
    ) -> None:
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList(
            [
                EchoV3Block(
                    dim=dim,
                    num_heads=num_heads,
                    permanent_heads=permanent_heads,
                    mlp_mult=mlp_mult,
                    chunk_size=chunk_size,
                )
                for _ in range(depth)
            ]
        )
        self.ln_f = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=not tie_weights)
        if tie_weights:
            nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)
            self.lm_head.weight = self.token_emb.weight

    def forward(self, idx: torch.Tensor, states: list | None = None, return_states: bool = False):
        x = self.token_emb(idx)
        new_states = []
        for i, blk in enumerate(self.blocks):
            st = states[i] if states is not None else None
            if return_states:
                x, nst = blk(x, state=st, return_state=True)
                new_states.append(nst)
            else:
                x = blk(x)
        logits = self.lm_head(self.ln_f(x))
        if return_states:
            return logits, new_states
        return logits
