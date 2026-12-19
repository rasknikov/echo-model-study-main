import torch

from transformer_baseline.model.attention import CausalSelfAttention
from transformer_baseline.model.block import TransformerBlock
from transformer_baseline.model.transformer_lm import TransformerBaselineLM


def main():
    torch.manual_seed(42)

    attn = CausalSelfAttention(dim=64, num_heads=4, block_size=32)
    x = torch.randn(2, 16, 64)
    y = attn(x)
    print("attention:", y.shape)
    assert y.shape == x.shape

    block = TransformerBlock(dim=64, num_heads=4, block_size=32)
    y = block(x)
    print("block:", y.shape)
    assert y.shape == x.shape

    model = TransformerBaselineLM(
        vocab_size=65,
        dim=64,
        depth=2,
        num_heads=4,
        block_size=32,
    )
    idx = torch.randint(0, 65, (8, 32))
    logits = model(idx)
    print("model:", logits.shape)
    assert logits.shape == (8, 32, 65)


if __name__ == "__main__":
    main()

