import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_causal_mask(block_size):
    if block_size <= 0:
        raise ValueError("block_size must be positive")

    mask = torch.tril(torch.ones(block_size, block_size, dtype=torch.bool))
    return mask.view(1, 1, block_size, block_size)


class CausalSelfAttention(nn.Module):
    def __init__(self, dim, num_heads=4, block_size=128):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.block_size = block_size

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

        self.register_buffer("causal_mask", build_causal_mask(block_size))

    def forward(self, x):
        B, T, D = x.shape
        if D != self.dim:
            raise ValueError("input dim must match model dim")
        if T > self.block_size:
            raise ValueError("sequence length cannot exceed block_size")

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        scores = q @ k.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)

        mask = self.causal_mask[:, :, :T, :T]
        scores = scores.masked_fill(~mask, float("-inf"))
        weights = F.softmax(scores, dim=-1)

        out = weights @ v
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(out)
