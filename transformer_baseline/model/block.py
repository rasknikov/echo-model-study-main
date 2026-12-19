import torch.nn as nn

from transformer_baseline.model.attention import CausalSelfAttention


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, block_size):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = CausalSelfAttention(
            dim,
            num_heads=num_heads,
            block_size=block_size,
        )
        self.ln2 = nn.LayerNorm(dim)
        self.ffwd = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x
