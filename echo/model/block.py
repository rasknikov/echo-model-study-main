import torch
import torch.nn as nn
from echo.model.attention import MultiFreqResonantAttention

class EchoBlock(nn.Module):
    def __init__(self, dim, num_heads, gamma_min=0.5, gamma_max=0.99, gamma_list=None):
        super().__init__()

        self.ln1 = nn.LayerNorm(dim)
        self.attn = MultiFreqResonantAttention(
            dim,
            num_heads=num_heads,
            gamma_min=gamma_min,
            gamma_max=gamma_max,
            gamma_list=gamma_list
        )
        self.ln2 = nn.LayerNorm(dim)
        self.ffwd = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4* dim, dim)
        )
        
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))

        return x