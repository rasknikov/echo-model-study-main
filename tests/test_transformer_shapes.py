import pytest
import torch


def test_transformer_baseline_imports():
    from transformer_baseline.model.attention import CausalSelfAttention
    from transformer_baseline.model.block import TransformerBlock
    from transformer_baseline.model.transformer_lm import TransformerBaselineLM

    assert CausalSelfAttention is not None
    assert TransformerBlock is not None
    assert TransformerBaselineLM is not None


def test_causal_self_attention_preserves_shape():
    from transformer_baseline.model.attention import CausalSelfAttention

    attn = CausalSelfAttention(dim=64, num_heads=4, block_size=32)
    x = torch.randn(2, 16, 64)
    y = attn(x)

    assert y.shape == x.shape


def test_causal_self_attention_requires_divisible_heads():
    from transformer_baseline.model.attention import CausalSelfAttention

    with pytest.raises(ValueError):
        CausalSelfAttention(dim=62, num_heads=4, block_size=32)


def test_build_causal_mask_creates_lower_triangular_mask():
    from transformer_baseline.model.attention import build_causal_mask

    mask = build_causal_mask(4)
    expected = torch.tensor(
        [
            [True, False, False, False],
            [True, True, False, False],
            [True, True, True, False],
            [True, True, True, True],
        ]
    )

    assert mask.shape == (1, 1, 4, 4)
    assert mask.dtype == torch.bool
    assert torch.equal(mask[0, 0], expected)


def test_build_causal_mask_requires_positive_block_size():
    from transformer_baseline.model.attention import build_causal_mask

    with pytest.raises(ValueError):
        build_causal_mask(0)


def test_causal_self_attention_does_not_use_future_tokens():
    from transformer_baseline.model.attention import CausalSelfAttention

    torch.manual_seed(42)
    attn = CausalSelfAttention(dim=16, num_heads=4, block_size=8)
    x1 = torch.randn(1, 6, 16)
    x2 = x1.clone()
    x2[:, 3:] = torch.randn_like(x2[:, 3:])

    y1 = attn(x1)
    y2 = attn(x2)

    assert torch.allclose(y1[:, :3], y2[:, :3], atol=1e-6)


def test_transformer_block_preserves_shape():
    from transformer_baseline.model.block import TransformerBlock

    block = TransformerBlock(dim=64, num_heads=4, block_size=32)
    x = torch.randn(2, 16, 64)
    y = block(x)

    assert y.shape == x.shape


def test_transformer_baseline_lm_returns_logits():
    from transformer_baseline.model.transformer_lm import TransformerBaselineLM

    model = TransformerBaselineLM(
        vocab_size=65,
        dim=64,
        depth=2,
        num_heads=4,
        block_size=32,
    )
    idx = torch.randint(0, 65, (8, 32))
    logits = model(idx)

    assert logits.shape == (8, 32, 65)


def test_build_position_indices_returns_sequence_positions():
    from transformer_baseline.model.transformer_lm import build_position_indices

    positions = build_position_indices(5, 8, torch.device("cpu"))

    assert positions.dtype == torch.long
    assert positions.tolist() == [0, 1, 2, 3, 4]


def test_build_position_indices_respects_block_size():
    from transformer_baseline.model.transformer_lm import build_position_indices

    with pytest.raises(ValueError):
        build_position_indices(9, 8, torch.device("cpu"))


def test_position_embeddings_broadcast_over_batch():
    from transformer_baseline.model.transformer_lm import TransformerBaselineLM

    model = TransformerBaselineLM(
        vocab_size=65,
        dim=32,
        depth=1,
        num_heads=4,
        block_size=8,
    )
    idx = torch.randint(0, 65, (3, 6))
    positions = torch.arange(idx.shape[1])

    token_embeddings = model.token_emb(idx)
    position_embeddings = model.pos_emb(positions)
    x = token_embeddings + position_embeddings

    assert token_embeddings.shape == (3, 6, 32)
    assert position_embeddings.shape == (6, 32)
    assert x.shape == (3, 6, 32)


def test_transformer_baseline_lm_respects_block_size():
    from transformer_baseline.model.transformer_lm import TransformerBaselineLM

    model = TransformerBaselineLM(
        vocab_size=65,
        dim=32,
        depth=1,
        num_heads=4,
        block_size=8,
    )
    idx = torch.randint(0, 65, (1, 9))

    with pytest.raises(ValueError):
        model(idx)


def test_transformer_find_d_model_matches_target_params():
    from transformer_baseline.model.sizing import find_d_model
    from transformer_baseline.model.transformer_lm import TransformerBaselineLM
    from transformer_baseline.utils.metrics import count_params

    builder = lambda vocab, d, depth, heads: TransformerBaselineLM(
        vocab,
        dim=d,
        depth=depth,
        num_heads=heads,
        block_size=16,
    )
    target = count_params(builder(65, 32, 1, 4))

    d_model, params = find_d_model(
        target,
        builder,
        heads=4,
        depth=1,
        vocab_size=65,
        min_d=32,
        max_d=64,
        tol=0.0,
    )

    assert d_model == 32
    assert params == target
