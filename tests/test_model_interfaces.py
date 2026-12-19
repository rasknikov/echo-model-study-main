import torch


def test_echo_and_transformer_share_language_model_interface():
    from echo.model.echo_v2 import EchoV2LLM
    from transformer_baseline.model.transformer_lm import TransformerBaselineLM

    vocab_size = 65
    batch_size = 2
    block_size = 8
    dim = 32
    depth = 1
    num_heads = 4

    idx = torch.randint(0, vocab_size, (batch_size, block_size))
    echo = EchoV2LLM(
        vocab_size=vocab_size,
        dim=dim,
        depth=depth,
        num_heads=num_heads,
    )
    transformer = TransformerBaselineLM(
        vocab_size=vocab_size,
        dim=dim,
        depth=depth,
        num_heads=num_heads,
        block_size=block_size,
    )

    echo_logits = echo(idx)
    transformer_logits = transformer(idx)

    expected_shape = (batch_size, block_size, vocab_size)
    assert echo_logits.shape == expected_shape
    assert transformer_logits.shape == expected_shape


def test_echo_and_transformer_expose_trainable_parameters():
    from echo.model.echo_v2 import EchoV2LLM
    from transformer_baseline.model.transformer_lm import TransformerBaselineLM
    from transformer_baseline.utils.metrics import count_params

    vocab_size = 65
    dim = 32
    depth = 1
    num_heads = 4

    echo = EchoV2LLM(vocab_size, dim=dim, depth=depth, num_heads=num_heads)
    transformer = TransformerBaselineLM(
        vocab_size,
        dim=dim,
        depth=depth,
        num_heads=num_heads,
        block_size=8,
    )

    assert count_params(echo) > 0
    assert count_params(transformer) > 0

