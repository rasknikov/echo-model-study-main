"""
Unit tests for Echo v4 (GQA complex keys, conv_kernel=4, Output Gate,
Windowed Chunk Streaming, causality, exact streaming, and hybrid mode).
"""

import torch

from echo.model.attention_v3 import EchoV3HolographicDeltaAttention
from echo.model.attention_v4 import EchoV4Attention
from echo.model.echo_v4 import EchoV4LLM
from echo.utils.metrics import count_params


def test_echo_v4_strict_causality():
    torch.manual_seed(0)
    model = EchoV4LLM(
        vocab_size=100, dim=64, depth=2, num_heads=4, num_kv_heads=2,
        permanent_heads=1, conv_kernel=4, chunk_size=16, window_chunks=2,
    )
    model.eval()
    x1 = torch.randint(0, 100, (2, 70))
    x2 = x1.clone()
    x2[:, 35:] = torch.randint(0, 100, (2, 35))

    with torch.no_grad():
        y1 = model(x1)
        y2 = model(x2)
    diff_past = (y1[:, :35] - y2[:, :35]).abs().max().item()
    assert diff_past == 0.0, f"Forward future leakage detected: {diff_past:.2e}"

    model.train()
    emb = model.token_emb(x1).detach().requires_grad_(True)
    h = emb
    for blk in model.blocks:
        h = blk(h)
    out = model.lm_head(model.ln_f(h))
    out[:, :35].sum().backward()
    grad_future = emb.grad[:, 35:].abs().max().item()
    assert grad_future == 0.0, f"Backward future leakage detected: {grad_future:.2e}"


def test_echo_v4_chunkwise_matches_recurrent_and_gradients():
    torch.manual_seed(1)
    attn_rec = EchoV4Attention(
        dim=32, num_heads=4, num_kv_heads=2, permanent_heads=1,
        conv_kernel=4, chunk_size=8, window_chunks=2, memory_efficient=False,
    )
    attn_win = EchoV4Attention(
        dim=32, num_heads=4, num_kv_heads=2, permanent_heads=1,
        conv_kernel=4, chunk_size=8, window_chunks=2, memory_efficient=True,
    )
    attn_win.load_state_dict(attn_rec.state_dict())

    x_rec = torch.randn(2, 50, 32, requires_grad=True)
    x_win = x_rec.detach().clone().requires_grad_(True)

    y_rec, (sr_rec, si_rec, c_rec) = attn_rec(x_rec, return_state=True, use_chunkwise=False)
    y_win, (sr_win, si_win, c_win) = attn_win(x_win, return_state=True, use_chunkwise=True)

    assert torch.allclose(y_rec, y_win, atol=1e-4, rtol=1e-4)
    assert torch.allclose(sr_rec, sr_win, atol=1e-4, rtol=1e-4)
    assert torch.allclose(si_rec, si_win, atol=1e-4, rtol=1e-4)
    assert c_rec.shape == (2, 32, 3) and torch.allclose(c_rec, c_win, atol=1e-6)

    w = torch.randn_like(y_rec)
    (y_rec * w).sum().backward()
    (y_win * w).sum().backward()

    assert torch.allclose(x_rec.grad, x_win.grad, atol=1e-4, rtol=1e-4)
    for (name, pr), (_, pw) in zip(attn_rec.named_parameters(), attn_win.named_parameters()):
        assert torch.allclose(pr.grad, pw.grad, atol=1e-4, rtol=1e-4), (
            f"Grad mismatch for {name}: {(pr.grad - pw.grad).abs().max().item():.2e}"
        )


def test_echo_v4_streaming_matches_full_forward():
    torch.manual_seed(2)
    model = EchoV4LLM(
        vocab_size=65, dim=32, depth=2, num_heads=4, num_kv_heads=2,
        permanent_heads=1, conv_kernel=4, chunk_size=16, window_chunks=2,
    ).eval()
    idx = torch.randint(0, 65, (2, 42))

    with torch.no_grad():
        logits_full = model(idx)
        l_pre, states = model(idx[:, :20], return_states=True)
        outs = [l_pre]
        for t in range(20, 42):
            lt, states = model(idx[:, t : t + 1], states=states, return_states=True)
            outs.append(lt)
        logits_stream = torch.cat(outs, dim=1)

    assert torch.allclose(logits_full, logits_stream, atol=1e-4, rtol=1e-4), (
        f"Streaming mismatch: {(logits_full - logits_stream).abs().max().item():.2e}"
    )


def test_echo_v4_leaner_than_v3_and_hybrid_amp_smoke():
    p_v3 = count_params(EchoV3HolographicDeltaAttention(dim=384, num_heads=6))
    p_v4 = count_params(EchoV4Attention(dim=384, num_heads=6, num_kv_heads=3))
    print(f"Attention params (dim=384, heads=6): Echo v3={p_v3:,} vs Echo v4={p_v4:,} ({(1 - p_v4/p_v3)*100:.1f}% fewer)")
    assert p_v4 < p_v3

    model = EchoV4LLM(
        vocab_size=65, dim=32, depth=2, num_heads=4, num_kv_heads=2,
        permanent_heads=1, conv_kernel=4, chunk_size=16, hybrid_attn_every=2,
    )
    idx = torch.randint(0, 65, (2, 40))
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        logits = model(idx)
        loss = logits.float().pow(2).mean()
    loss.backward()
    assert torch.isfinite(logits).all()


if __name__ == "__main__":
    test_echo_v4_strict_causality()
    test_echo_v4_chunkwise_matches_recurrent_and_gradients()
    test_echo_v4_streaming_matches_full_forward()
    test_echo_v4_leaner_than_v3_and_hybrid_amp_smoke()
    print("ALL ECHO V4 TESTS PASSED!")
