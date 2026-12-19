"""
Modern Transformer Baseline (Llama-style):
  - RoPE (Rotary Positional Embeddings) — extrapolacao de comprimento sem pos_emb fixo
  - FlashAttention / SDPA (F.scaled_dot_product_attention(..., is_causal=True))
  - RMSNorm + SwiGLU FFN
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * self.weight


def apply_rope(x: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """Applies Rotary Positional Embeddings to x of shape (B, H, T, d)."""
    _, _, T, d = x.shape
    half = d // 2
    freqs = 1.0 / (base ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    t = torch.arange(T, device=x.device, dtype=torch.float32)
    angles = torch.outer(t, freqs)  # (T, d/2)
    cos = torch.cos(angles).view(1, 1, T, half).to(x.dtype)
    sin = torch.sin(angles).view(1, 1, T, half).to(x.dtype)
    x1, x2 = x[..., :half], x[..., half : 2 * half]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class ModernCausalSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        if (dim // num_heads) % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, T, d)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        q = apply_rope(q)
        k = apply_rope(k)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(out)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_mult: float = 8 / 3) -> None:
        super().__init__()
        hidden = int(dim * hidden_mult)
        # Round to multiple of 16 for Tensor Core efficiency
        hidden = ((hidden + 15) // 16) * 16
        self.w_gate = nn.Linear(dim, hidden, bias=False)
        self.w_up = nn.Linear(dim, hidden, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class ModernTransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.ln1 = RMSNorm(dim)
        self.attn = ModernCausalSelfAttention(dim, num_heads=num_heads)
        self.ln2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class ModernTransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        dim: int = 384,
        depth: int = 6,
        num_heads: int = 6,
        tie_weights: bool = True,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.token_emb = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList(
            [ModernTransformerBlock(dim, num_heads=num_heads) for _ in range(depth)]
        )
        self.ln_f = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        if tie_weights:
            nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)
            self.lm_head.weight = self.token_emb.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.token_emb(idx)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.ln_f(x))
