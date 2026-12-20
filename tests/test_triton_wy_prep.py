"""
CUDA/Triton equivalence test for the Fused WY Prep & Triangular Inversion kernel
(`echo/model/triton_wy_prep.py`) in both fp32 and fp16.
"""

import torch

from echo.model.triton_wy_prep import HAS_TRITON, wy_prep, wy_prep_pytorch


def test_triton_wy_prep_matches_pytorch():
    if not (HAS_TRITON and torch.cuda.is_available()):
        print("Skipping Triton WY prep CUDA test (no CUDA/Triton locally).")
        return

    torch.manual_seed(42)
    B, H, N, C = 2, 4, 8, 64

    for dtype, atol in [(torch.float32, 1e-3), (torch.float16, 2e-2)]:
        KK0 = torch.randn(B, H, N, C, C, device="cuda", dtype=dtype) * 0.15
        QK0 = torch.randn(B, H, N, C, C, device="cuda", dtype=dtype) * 0.15
        g0 = torch.empty(B, H, N, C, device="cuda", dtype=torch.float32).uniform_(0.6, 1.0)
        b0 = torch.empty(B, H, N, C, device="cuda", dtype=torch.float32).uniform_(0.1, 0.9)

        def clone_req(t):
            return t.detach().clone().requires_grad_(True)

        ref_in = [clone_req(t) for t in (KK0, QK0, g0, b0)]
        tri_in = [clone_req(t) for t in (KK0, QK0, g0, b0)]

        out_ref = wy_prep_pytorch(*ref_in)
        out_tri = wy_prep(*tri_in, use_triton=True)

        ws = [torch.randn_like(o.float()) for o in out_ref]
        sum((o.float() * w).sum() for o, w in zip(out_ref, ws)).backward()
        sum((o.float() * w).sum() for o, w in zip(out_tri, ws)).backward()

        out_names = ["T_inv", "M", "G", "G_prev", "d_end", "G_end"]
        max_odiff = 0.0
        for name, o_r, o_t in zip(out_names, out_ref, out_tri):
            d = (o_r.float() - o_t.float()).abs().max().item()
            max_odiff = max(max_odiff, d)
            assert d < atol, f"[{dtype}] Output {name} mismatch: {d:.2e}"

        in_names = ["KK", "QK", "g", "b"]
        max_gdiff = 0.0
        for name, t_r, t_t in zip(in_names, ref_in, tri_in):
            gd = (t_r.grad.float() - t_t.grad.float()).abs().max().item()
            max_gdiff = max(max_gdiff, gd)
            assert gd < atol * 5, f"[{dtype}] Grad {name} mismatch: {gd:.2e}"

        print(f"PASS Triton WY Prep ({dtype}) | max_out_diff={max_odiff:.2e} | max_grad_diff={max_gdiff:.2e}")


if __name__ == "__main__":
    test_triton_wy_prep_matches_pytorch()
