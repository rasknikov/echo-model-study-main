import torch
import torch.nn as nn

from transformer_baseline.model.block import TransformerBlock


def build_position_indices(seq_len, block_size, device):
    if seq_len > block_size:
        raise ValueError("sequence length cannot exceed block_size")

    return torch.arange(seq_len, device=device)


class TransformerBaselineLM(nn.Module):
    def __init__(self, vocab_size, dim=128, depth=4, num_heads=4, block_size=128):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.block_size = block_size

        self.token_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Embedding(block_size, dim)
        self.blocks = nn.Sequential(
            *[
                TransformerBlock(
                    dim,
                    num_heads=num_heads,
                    block_size=block_size,
                )
                for _ in range(depth)
            ]
        )
        self.ln_f = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        positions = build_position_indices(T, self.block_size, idx.device)
        token_embeddings = self.token_emb(idx)
        position_embeddings = self.pos_emb(positions)

        x = token_embeddings + position_embeddings
        x = self.blocks(x)
        x = self.ln_f(x)
        return self.lm_head(x)
