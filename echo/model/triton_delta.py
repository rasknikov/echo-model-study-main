"""
Echo v3 Turbo — Fused Triton Kernel for Inter-Chunk Holographic Delta Recurrence
================================================================================
Substitui o loop Python `for n in range(N):` do WY Chunkwise por 1 único launch
Triton no forward e 1 único launch Triton no backward, mantendo o estado S (2d x d)
nos registradores/SRAM da GPU durante todos os N chunks:

  Forward (n = 0 .. N-1):
    Delta_n = U_n - W_n @ S_{n-1}
    Y_n     = GQ_n @ S_{n-1} + M_n @ Delta_n
    S_n     = G_end_n * S_{n-1} + K_end_n @ Delta_n

  Backward (n = N-1 .. 0):
    dDelta_n = M_n^T @ dY_n + K_end_n^T @ dS_n
    dS_{n-1} = G_end_n * dS_n + GQ_n^T @ dY_n - W_n^T @ dDelta_n
    + 5 batched cuBLAS GEMMs paralelos para dU, dW, dGQ, dM, dK_end, dG_end.

Fallback automático para PyTorch puro em CPU ou quando Triton não está disponível.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def can_use_triton(C: int, d: int, device: torch.device) -> bool:
    """Checks whether the fused Triton kernel can run for this (C, d, device)."""
    return (
        HAS_TRITON
        and device.type == "cuda"
        and _is_power_of_two(C)
        and _is_power_of_two(d)
        and 16 <= C <= 64
        and 16 <= d <= 64
    )


if HAS_TRITON:

    @triton.jit
    def _delta_chunk_fwd_kernel(
        U_ptr,
        W_ptr,
        GQ_ptr,
        M_ptr,
        KE_ptr,
        GE_ptr,
        S0_ptr,
        Y_ptr,
        SF_ptr,
        SH_ptr,
        N: tl.constexpr,
        C: tl.constexpr,
        D2: tl.constexpr,
        D: tl.constexpr,
        BLOCK_V: tl.constexpr,
        SAVE_S_HIST: tl.constexpr,
    ):
        bh = tl.program_id(0)
        v_blk = tl.program_id(1)

        c_offs = tl.arange(0, C)
        k_offs = tl.arange(0, D2)
        v_offs = v_blk * BLOCK_V + tl.arange(0, BLOCK_V)
        v_mask = v_offs < D

        # Base pointers for this (b, h) slice
        U_base = U_ptr + bh * (N * C * D)
        W_base = W_ptr + bh * (N * C * D2)
        GQ_base = GQ_ptr + bh * (N * C * D2)
        M_base = M_ptr + bh * (N * C * C)
        KE_base = KE_ptr + bh * (N * D2 * C)
        GE_base = GE_ptr + bh * N
        Y_base = Y_ptr + bh * (N * C * D)
        SH_base = SH_ptr + bh * (N * D2 * D)

        # Load initial state S0 (D2, BLOCK_V) in fp32 and keep in registers across all N chunks
        s0_ptrs = S0_ptr + bh * (D2 * D) + k_offs[:, None] * D + v_offs[None, :]
        S = tl.load(s0_ptrs, mask=v_mask[None, :], other=0.0).to(tl.float32)

        for n in range(N):
            if SAVE_S_HIST:
                sh_ptrs = SH_base + n * (D2 * D) + k_offs[:, None] * D + v_offs[None, :]
                tl.store(sh_ptrs, S.to(SH_ptr.dtype.element_ty), mask=v_mask[None, :])

            u_ptrs = U_base + n * (C * D) + c_offs[:, None] * D + v_offs[None, :]
            w_ptrs = W_base + n * (C * D2) + c_offs[:, None] * D2 + k_offs[None, :]
            u_n = tl.load(u_ptrs, mask=v_mask[None, :], other=0.0)
            w_n = tl.load(w_ptrs)

            s_c = S.to(w_n.dtype)
            delta_n = u_n.to(tl.float32) - tl.dot(w_n, s_c)

            gq_ptrs = GQ_base + n * (C * D2) + c_offs[:, None] * D2 + k_offs[None, :]
            m_ptrs = M_base + n * (C * C) + c_offs[:, None] * C + c_offs[None, :]
            gq_n = tl.load(gq_ptrs)
            m_n = tl.load(m_ptrs)

            delta_c = delta_n.to(m_n.dtype)
            y_n = tl.dot(gq_n, s_c) + tl.dot(m_n, delta_c)

            y_ptrs = Y_base + n * (C * D) + c_offs[:, None] * D + v_offs[None, :]
            tl.store(y_ptrs, y_n.to(Y_ptr.dtype.element_ty), mask=v_mask[None, :])

            g_n = tl.load(GE_base + n).to(tl.float32)
            ke_ptrs = KE_base + n * (D2 * C) + k_offs[:, None] * C + c_offs[None, :]
            ke_n = tl.load(ke_ptrs)
            S = g_n * S + tl.dot(ke_n, delta_c)

        sf_ptrs = SF_ptr + bh * (D2 * D) + k_offs[:, None] * D + v_offs[None, :]
        tl.store(sf_ptrs, S, mask=v_mask[None, :])

    @triton.jit
    def _delta_chunk_bwd_kernel(
        W_ptr,
        GQ_ptr,
        M_ptr,
        KE_ptr,
        GE_ptr,
        DY_ptr,
        DSF_ptr,
        DDELTA_ptr,
        DSOUT_ptr,
        DS0_ptr,
        N: tl.constexpr,
        C: tl.constexpr,
        D2: tl.constexpr,
        D: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        bh = tl.program_id(0)
        v_blk = tl.program_id(1)

        c_offs = tl.arange(0, C)
        k_offs = tl.arange(0, D2)
        v_offs = v_blk * BLOCK_V + tl.arange(0, BLOCK_V)
        v_mask = v_offs < D

        W_base = W_ptr + bh * (N * C * D2)
        GQ_base = GQ_ptr + bh * (N * C * D2)
        M_base = M_ptr + bh * (N * C * C)
        KE_base = KE_ptr + bh * (N * D2 * C)
        GE_base = GE_ptr + bh * N
        DY_base = DY_ptr + bh * (N * C * D)
        DD_base = DDELTA_ptr + bh * (N * C * D)
        DSO_base = DSOUT_ptr + bh * (N * D2 * D)

        dsf_ptrs = DSF_ptr + bh * (D2 * D) + k_offs[:, None] * D + v_offs[None, :]
        dS = tl.load(dsf_ptrs, mask=v_mask[None, :], other=0.0).to(tl.float32)

        for step in range(N):
            n = N - 1 - step

            dso_ptrs = DSO_base + n * (D2 * D) + k_offs[:, None] * D + v_offs[None, :]
            tl.store(dso_ptrs, dS.to(DSOUT_ptr.dtype.element_ty), mask=v_mask[None, :])

            dy_ptrs = DY_base + n * (C * D) + c_offs[:, None] * D + v_offs[None, :]
            m_ptrs = M_base + n * (C * C) + c_offs[:, None] * C + c_offs[None, :]
            ke_ptrs = KE_base + n * (D2 * C) + k_offs[:, None] * C + c_offs[None, :]

            dy_n = tl.load(dy_ptrs, mask=v_mask[None, :], other=0.0)
            m_n = tl.load(m_ptrs)
            ke_n = tl.load(ke_ptrs)

            ds_c = dS.to(ke_n.dtype)
            ddelta_n = tl.dot(tl.trans(m_n), dy_n) + tl.dot(tl.trans(ke_n), ds_c)

            dd_ptrs = DD_base + n * (C * D) + c_offs[:, None] * D + v_offs[None, :]
            tl.store(dd_ptrs, ddelta_n.to(DDELTA_ptr.dtype.element_ty), mask=v_mask[None, :])

            g_n = tl.load(GE_base + n).to(tl.float32)
            gq_ptrs = GQ_base + n * (C * D2) + c_offs[:, None] * D2 + k_offs[None, :]
            w_ptrs = W_base + n * (C * D2) + c_offs[:, None] * D2 + k_offs[None, :]
            gq_n = tl.load(gq_ptrs)
            w_n = tl.load(w_ptrs)

            ddelta_c = ddelta_n.to(w_n.dtype)
            dS = g_n * dS + tl.dot(tl.trans(gq_n), dy_n) - tl.dot(tl.trans(w_n), ddelta_c)

        ds0_ptrs = DS0_ptr + bh * (D2 * D) + k_offs[:, None] * D + v_offs[None, :]
        tl.store(ds0_ptrs, dS, mask=v_mask[None, :])


class _TritonDeltaChunkRecurrence(torch.autograd.Function):
    @staticmethod
    def forward(ctx, U, W, GQ, M, K_end, G_end, S0):
        # Ensure contiguous layouts for direct pointer arithmetic in Triton
        U = U.contiguous()
        W = W.contiguous()
        GQ = GQ.contiguous()
        M = M.contiguous()
        K_end = K_end.contiguous()
        G_end = G_end.float().contiguous()
        S0 = S0.float().contiguous()

        B, H, N, C, d = U.shape
        D2 = 2 * d
        BH = B * H
        BLOCK_V = 32 if d >= 32 else d

        Y = torch.empty_like(U)
        S_final = torch.empty((B, H, D2, d), device=U.device, dtype=torch.float32)
        need_bwd = any(ctx.needs_input_grad)
        S_hist = (
            torch.empty((B, H, N, D2, d), device=U.device, dtype=U.dtype)
            if need_bwd
            else torch.empty((1,), device=U.device, dtype=U.dtype)
        )

        stages = 1 if U.dtype == torch.float32 else 2
        grid = (BH, triton.cdiv(d, BLOCK_V))
        _delta_chunk_fwd_kernel[grid](
            U, W, GQ, M, K_end, G_end, S0,
            Y, S_final, S_hist,
            N=N, C=C, D2=D2, D=d,
            BLOCK_V=BLOCK_V,
            SAVE_S_HIST=need_bwd,
            num_warps=4,
            num_stages=stages,
        )

        if need_bwd:
            ctx.save_for_backward(U, W, GQ, M, K_end, G_end, S_hist)
        return Y, S_final

    @staticmethod
    def backward(ctx, dY, dS_final):
        U, W, GQ, M, K_end, G_end, S_hist = ctx.saved_tensors
        B, H, N, C, d = U.shape
        D2 = 2 * d
        BH = B * H
        BLOCK_V = 32 if d >= 32 else d

        dY = dY.to(U.dtype).contiguous()
        if dS_final is None:
            dS_final = torch.zeros((B, H, D2, d), device=U.device, dtype=torch.float32)
        else:
            dS_final = dS_final.float().contiguous()

        dDelta = torch.empty_like(U)
        dS_out = torch.empty((B, H, N, D2, d), device=U.device, dtype=U.dtype)
        dS0 = torch.empty((B, H, D2, d), device=U.device, dtype=torch.float32)

        stages = 1 if U.dtype == torch.float32 else 2
        grid = (BH, triton.cdiv(d, BLOCK_V))
        _delta_chunk_bwd_kernel[grid](
            W, GQ, M, K_end, G_end, dY, dS_final,
            dDelta, dS_out, dS0,
            N=N, C=C, D2=D2, D=d,
            BLOCK_V=BLOCK_V,
            num_warps=4,
            num_stages=stages,
        )

        # 5 batched cuBLAS Tensor Core GEMMs in parallel across all N chunks
        Delta = U - torch.matmul(W, S_hist)
        dU = dDelta
        dW = -torch.matmul(dDelta, S_hist.transpose(-1, -2))
        dGQ = torch.matmul(dY, S_hist.transpose(-1, -2))
        dM = torch.matmul(dY, Delta.transpose(-1, -2))
        dK_end = torch.matmul(dS_out, Delta.transpose(-1, -2))
        dG_end = (dS_out.float() * S_hist.float()).sum(dim=(-1, -2))

        return dU, dW, dGQ, dM, dK_end, dG_end, dS0


def delta_chunk_recurrence_pytorch(U, W, GQ, M, K_end, G_end, S0):
    """Exact PyTorch reference for the inter-chunk WY recurrence."""
    orig_dtype = U.dtype
    N = U.shape[2]
    S = S0.float()
    G_end_e = G_end.float().unsqueeze(-1).unsqueeze(-1)
    ys = []
    for n in range(N):
        S_c = S.to(orig_dtype)
        delta_n = U[:, :, n] - torch.matmul(W[:, :, n], S_c)
        y_n = torch.matmul(GQ[:, :, n], S_c) + torch.matmul(M[:, :, n], delta_n)
        ys.append(y_n)
        S = G_end_e[:, :, n] * S + torch.matmul(K_end[:, :, n], delta_n).float()
    Y = torch.stack(ys, dim=2)
    return Y, S


def delta_chunk_recurrence(U, W, GQ, M, K_end, G_end, S0, use_triton: bool = True):
    """Dispatches to the fused Triton kernel on CUDA when eligible, else PyTorch."""
    C, d = U.shape[3], U.shape[4]
    if use_triton and can_use_triton(C, d, U.device):
        return _TritonDeltaChunkRecurrence.apply(U, W, GQ, M, K_end, G_end, S0)
    return delta_chunk_recurrence_pytorch(U, W, GQ, M, K_end, G_end, S0)
