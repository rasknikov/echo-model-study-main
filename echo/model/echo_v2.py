import torch.nn as nn
from echo.model.block import EchoBlock

class EchoV2LLM(nn.Module):
    def __init__(self, vocab_size, dim=128, depth=4, num_heads=4, gamma_min=0.5, gamma_max=0.99, gamma_list=None):
        super().__init__()

        self.token_emb = nn.Embedding(vocab_size, dim)
        self.blocks = nn.Sequential(
            *[
                EchoBlock(
                    dim,
                    num_heads,
                    gamma_min=gamma_min,
                    gamma_max=gamma_max,
                    gamma_list=gamma_list
                )
                
                for _ in range(depth)
            ]
        )

        self.ln_f = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size)

    def forward(self, idx):
        x = self.token_emb(idx)
        x = self.blocks(x)
        x = self.ln_f(x)
        return self.lm_head(x)