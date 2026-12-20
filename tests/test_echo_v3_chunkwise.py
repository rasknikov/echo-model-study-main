"""
Unit tests verifying exact mathematical equivalence between the recurrent and
chunkwise parallel (WY representation) forward/backward passes of Echo v3.
"""

import torch

from echo.model.attention_v3 import EchoV3HolographicDeltaAttention
from echo.model.echo_v3 import EchoV3LLM


def test_chunkwise_matches_recurrent_outputs_and_states():
    torch.manual_seed(0)
    for perm_heads in (0, 1, 4):
        attn = EchoV3HolographicDeltaAttention(
            dim=32, num_heads=4, permanent_heads=perm_heads, chunk_size=16
        )
        attn.eval()

        for T in (1, 2, 13, 16, 32, 50, 64):
            x = torch.randn(2, T, 32)
            with torch.no_grad():
                out_rec, (s_re_rec, s_im_rec, c_rec) = attn(x, return_state=True, use_chunkwise=False)
                out_chk, (s_re_chk, s_im_chk, c_chk) = attn(x, return_state=True, use_chunkwise=True)

            assert torch.allclose(out_rec, out_chk, atol=1e-4, rtol=1e-4), (
                f"Output mismatch (perm={perm_heads}, T={T}): "
                f"max_diff={(out_rec - out_chk).abs().max().item():.2e}"
            )
            assert torch.allclose(s_re_rec, s_re_chk, atol=1e-4, rtol=1e-4), (
                f"S_re mismatch (perm={perm_heads}, T={T}): "
                f"max_diff={(s_re_rec - s_re_chk).abs().max().item():.2e}"
            )
            assert torch.allclose(s_im_rec, s_im_chk, atol=1e-4, rtol=1e-4), (
                f"S_im mismatch (perm={perm_heads}, T={T}): "
                f"max_diff={(s_im_rec - s_im_chk).abs().max().item():.2e}"
            )
            assert torch.allclose(c_rec, c_chk, atol=1e-6)


def test_chunkwise_matches_recurrent_with_initial_state():
    torch.manual_seed(1)
    attn = EchoV3HolographicDeltaAttention(dim=32, num_heads=4, permanent_heads=1, chunk_size=16)
    attn.eval()

    x = torch.randn(2, 45, 32)
    init_state = (torch.randn(2, 4, 8, 8) * 0.5, torch.randn(2, 4, 8, 8) * 0.5)

    with torch.no_grad():
        out_rec, (s_re_rec, s_im_rec, c_rec) = attn(
            x, state=init_state, return_state=True, use_chunkwise=False
        )
        out_chk, (s_re_chk, s_im_chk, c_chk) = attn(
            x, state=init_state, return_state=True, use_chunkwise=True
        )

    assert torch.allclose(out_rec, out_chk, atol=1e-4, rtol=1e-4)
    assert torch.allclose(s_re_rec, s_re_chk, atol=1e-4, rtol=1e-4)
    assert torch.allclose(s_im_rec, s_im_chk, atol=1e-4, rtol=1e-4)
    assert torch.allclose(c_rec, c_chk, atol=1e-6)


def test_streaming_token_by_token_matches_full_forward():
    torch.manual_seed(7)
    model = EchoV3LLM(vocab_size=65, dim=32, depth=2, num_heads=4, permanent_heads=1, chunk_size=16)
    model.eval()
    idx = torch.randint(0, 65, (2, 40))

    with torch.no_grad():
        logits_full = model(idx)
        # Prefill 20 tokens, then stream 20 tokens one by one
        logits_pre, states = model(idx[:, :20], return_states=True)
        stream_outs = [logits_pre]
        for t in range(20, 40):
            lt, states = model(idx[:, t : t + 1], states=states, return_states=True)
            stream_outs.append(lt)
        logits_stream = torch.cat(stream_outs, dim=1)

    assert torch.allclose(logits_full, logits_stream, atol=1e-4, rtol=1e-4), (
        f"Streaming mismatch: max_diff={(logits_full - logits_stream).abs().max().item():.2e}"
    )


def test_chunkwise_matches_recurrent_gradients():
    torch.manual_seed(2)
    attn_rec = EchoV3HolographicDeltaAttention(dim=32, num_heads=4, permanent_heads=1, chunk_size=16)
    attn_chk = EchoV3HolographicDeltaAttention(dim=32, num_heads=4, permanent_heads=1, chunk_size=16)
    attn_chk.load_state_dict(attn_rec.state_dict())

    x_rec = torch.randn(2, 50, 32, requires_grad=True)
    x_chk = x_rec.detach().clone().requires_grad_(True)

    s_re_rec = torch.randn(2, 4, 8, 8, requires_grad=True)
    s_im_rec = torch.randn(2, 4, 8, 8, requires_grad=True)
    s_re_chk = s_re_rec.detach().clone().requires_grad_(True)
    s_im_chk = s_im_rec.detach().clone().requires_grad_(True)

    y_rec, (fs_re_rec, fs_im_rec, _) = attn_rec(
        x_rec, state=(s_re_rec, s_im_rec), return_state=True, use_chunkwise=False
    )
    y_chk, (fs_re_chk, fs_im_chk, _) = attn_chk(
        x_chk, state=(s_re_chk, s_im_chk), return_state=True, use_chunkwise=True
    )

    w_y = torch.randn_like(y_rec)
    w_s = torch.randn_like(fs_re_rec)
    ((y_rec * w_y).sum() + (fs_re_rec * w_s).sum() + (fs_im_rec * w_s).sum()).backward()
    ((y_chk * w_y).sum() + (fs_re_chk * w_s).sum() + (fs_im_chk * w_s).sum()).backward()

    assert torch.allclose(x_rec.grad, x_chk.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(s_re_rec.grad, s_re_chk.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(s_im_rec.grad, s_im_chk.grad, atol=1e-4, rtol=1e-4)

    for (name, p_rec), (_, p_chk) in zip(attn_rec.named_parameters(), attn_chk.named_parameters()):
        assert p_rec.grad is not None and p_chk.grad is not None, f"Missing grad for {name}"
        assert torch.allclose(p_rec.grad, p_chk.grad, atol=1e-4, rtol=1e-4), (
            f"Grad mismatch for {name}: max_diff={(p_rec.grad - p_chk.grad).abs().max().item():.2e}"
        )


def test_echo_v3_llm_smoke():
    torch.manual_seed(3)
    model = EchoV3LLM(vocab_size=65, dim=64, depth=2, num_heads=4, permanent_heads=1)
    idx = torch.randint(0, 65, (2, 50))
    logits, states = model(idx, return_states=True)
    assert logits.shape == (2, 50, 65)
    assert len(states) == 2
    # Streaming single-token continuation
    next_tok = torch.randint(0, 65, (2, 1))
    next_logits, next_states = model(next_tok, states=states, return_states=True)
    assert next_logits.shape == (2, 1, 65)
    assert len(next_states) == 2


def test_amp_bfloat16_autocast_smoke():
    torch.manual_seed(4)
    model = EchoV3LLM(
        vocab_size=65, dim=32, depth=2, num_heads=4, permanent_heads=1, chunk_size=16, tie_weights=True
    )
    idx = torch.randint(0, 65, (2, 40))
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        logits = model(idx)
        loss = logits.float().pow(2).mean()
    loss.backward()
    assert torch.isfinite(logits).all()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_windowed_chunk_streaming_exact_equivalence():
    torch.manual_seed(9)
    attn_rec = EchoV3HolographicDeltaAttention(
        dim=32, num_heads=4, permanent_heads=1, chunk_size=16, window_chunks=2, memory_efficient=True
    )
    attn_win = EchoV3HolographicDeltaAttention(
        dim=32, num_heads=4, permanent_heads=1, chunk_size=16, window_chunks=2, memory_efficient=True
    )
    attn_win.load_state_dict(attn_rec.state_dict())

    # T=110 crosses 4 streaming windows (window_tokens=32) with partial last window
    x_rec = torch.randn(2, 110, 32, requires_grad=True)
    x_win = x_rec.detach().clone().requires_grad_(True)

    y_rec, (sr_r, si_r, c_r) = attn_rec(x_rec, return_state=True, use_chunkwise=False)
    y_win, (sr_w, si_w, c_w) = attn_win(x_win, return_state=True, use_chunkwise=True)

    assert torch.allclose(y_rec, y_win, atol=1e-4, rtol=1e-4), (
        f"Windowed out mismatch: {(y_rec - y_win).abs().max().item():.2e}"
    )
    assert torch.allclose(sr_r, sr_w, atol=1e-4, rtol=1e-4)
    assert torch.allclose(si_r, si_w, atol=1e-4, rtol=1e-4)
    assert torch.allclose(c_r, c_w, atol=1e-6)

    w = torch.randn_like(y_rec)
    (y_rec * w).sum().backward()
    (y_win * w).sum().backward()

    assert torch.allclose(x_rec.grad, x_win.grad, atol=1e-4, rtol=1e-4)
    for (name, pr), (_, pw) in zip(attn_rec.named_parameters(), attn_win.named_parameters()):
        assert torch.allclose(pr.grad, pw.grad, atol=1e-4, rtol=1e-4), (
            f"Windowed grad mismatch for {name}: {(pr.grad - pw.grad).abs().max().item():.2e}"
        )


if __name__ == "__main__":
    test_chunkwise_matches_recurrent_outputs_and_states()
    test_chunkwise_matches_recurrent_with_initial_state()
    test_streaming_token_by_token_matches_full_forward()
    test_chunkwise_matches_recurrent_gradients()
    test_echo_v3_llm_smoke()
    test_amp_bfloat16_autocast_smoke()
    test_windowed_chunk_streaming_exact_equivalence()
    print("ALL ECHO V3 CHUNKWISE TESTS PASSED!")
