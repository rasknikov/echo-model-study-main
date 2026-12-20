"""
CUDA/Triton equivalence test for Echo v3 Turbo (`echo/model/triton_delta.py`).
Verifies forward outputs, final state, and all 7 backward gradients against
the exact PyTorch reference in both fp32 and fp16.
"""

import torch

from echo.model.triton_delta import (
    HAS_TRITON,
    delta_chunk_recurrence,
    delta_chunk_recurrence_pytorch,
)


def test_triton_matches_pytorch_fwd_and_bwd():
    if not (HAS_TRITON and torch.cuda.is_available()):
        print("Skipping Triton CUDA test (no CUDA/Triton available locally).")
        return

    torch.manual_seed(42)
    B, H, N, C, d = 2, 4, 8, 64, 64
    D2 = 2 * d

    for dtype, atol in [(torch.float32, 1e-3), (torch.float16, 2e-2)]:
        U0 = (torch.randn(B, H, N, C, d, device="cuda", dtype=dtype) * 0.2)
        W0 = (torch.randn(B, H, N, C, D2, device="cuda", dtype=dtype) * 0.1)
        GQ0 = (torch.randn(B, H, N, C, D2, device="cuda", dtype=dtype) * 0.1)
        M0 = (torch.randn(B, H, N, C, C, device="cuda", dtype=dtype) * 0.1)
        KE0 = (torch.randn(B, H, N, D2, C, device="cuda", dtype=dtype) * 0.1)
        GE0 = torch.empty(B, H, N, device="cuda", dtype=torch.float32).uniform_(0.5, 1.0)
        S0_init = torch.randn(B, H, D2, d, device="cuda", dtype=torch.float32) * 0.2

        def clone_req(t):
            return t.detach().clone().requires_grad_(True)

        ref_in = [clone_req(t) for t in (U0, W0, GQ0, M0, KE0, GE0, S0_init)]
        tri_in = [clone_req(t) for t in (U0, W0, GQ0, M0, KE0, GE0, S0_init)]

        Y_ref, SF_ref = delta_chunk_recurrence_pytorch(*ref_in)
        Y_tri, SF_tri = delta_chunk_recurrence(*tri_in, use_triton=True)

        wY = torch.randn_like(Y_ref)
        wS = torch.randn_like(SF_ref)
        ((Y_ref.float() * wY.float()).sum() + (SF_ref * wS).sum()).backward()
        ((Y_tri.float() * wY.float()).sum() + (SF_tri * wS).sum()).backward()

        y_diff = (Y_ref.float() - Y_tri.float()).abs().max().item()
        sf_diff = (SF_ref - SF_tri).abs().max().item()
        assert y_diff < atol, f"[{dtype}] Y mismatch: {y_diff:.2e}"
        assert sf_diff < atol, f"[{dtype}] S_final mismatch: {sf_diff:.2e}"

        names = ["U", "W", "GQ", "M", "K_end", "G_end", "S0"]
        max_gdiff = 0.0
        for name, tr, tt in zip(names, ref_in, tri_in):
            gd = (tr.grad.float() - tt.grad.float()).abs().max().item()
            max_gdiff = max(max_gdiff, gd)
            assert gd < atol * 5, f"[{dtype}] Grad {name} mismatch: {gd:.2e}"

        print(f"PASS Triton vs PyTorch ({dtype}) | Y_diff={y_diff:.2e} | SF_diff={sf_diff:.2e} | max_grad_diff={max_gdiff:.2e}")


if __name__ == "__main__":
    test_triton_matches_pytorch_fwd_and_bwd()
