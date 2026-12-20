"""
Echo v4 — Fused Triton WY Preparation & Block-Triangular Inversion Kernel
=========================================================================
Funde TODO o estágio intra-chunk (log_g, cumsum, decay_A, decay_M, d_end, G_end
e inversão triangular exata (I + A)^{-1}) em 1 único launch Triton no forward e
1 único launch Triton no backward, eliminando ~20 launches PyTorch eager e
substituindo cuBLAS fp32 `solve_triangular` por inversão exata na SRAM:

    (I + A)^{-1} = (I - A)(I + A^2)(I + A^4)...(I + A^{C/2})

com gradiente analítico exato:
    dA = tril_strict(-T^T @ dT @ T^T)

Fallback automático para PyTorch em CPU ou quando Triton não está disponível.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False


def can_use_triton_wy(C: int, device: torch.device) -> bool:
    return HAS_TRITON and device.type == "cuda" and C in (16, 32, 64)


if HAS_TRITON:

    @triton.jit
    def _wy_prep_fwd_kernel(
        KK_ptr,
        QK_ptr,
        G_in_ptr,
        B_in_ptr,
        TINV_ptr,
        M_ptr,
        G_out_ptr,
        GP_out_ptr,
        DE_out_ptr,
        GE_out_ptr,
        C: tl.constexpr,
        USE_FP16_DOT: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, C)
        mat_offs = offs[:, None] * C + offs[None, :]

        g = tl.load(G_in_ptr + pid * C + offs).to(tl.float32)
        b = tl.load(B_in_ptr + pid * C + offs).to(tl.float32)

        log_g = tl.log(tl.maximum(g, 1e-7))
        cs = tl.cumsum(log_g, axis=0)
        cs_prev = cs - log_g
        cs_last = tl.sum(log_g, axis=0)

        G = tl.exp(cs)
        G_prev = tl.exp(cs_prev)
        d_end = tl.exp(cs_last - cs)
        G_end = tl.exp(cs_last)

        tl.store(G_out_ptr + pid * C + offs, G)
        tl.store(GP_out_ptr + pid * C + offs, G_prev)
        tl.store(DE_out_ptr + pid * C + offs, d_end)
        tl.store(GE_out_ptr + pid, G_end)

        # Strictly lower-triangular A = b * exp(cs_prev_i - cs_j) * KK
        mask_s = offs[:, None] > offs[None, :]
        diff_A = tl.where(mask_s, cs_prev[:, None] - cs[None, :], 0.0)
        decay_A = tl.where(mask_s, tl.exp(diff_A), 0.0)
        kk = tl.load(KK_ptr + pid * (C * C) + mat_offs).to(tl.float32)
        A = b[:, None] * decay_A * kk

        # Exact inversion: T = (I - A)(I + A^2)(I + A^4)...(I + A^{C/2})
        eye = tl.where(offs[:, None] == offs[None, :], 1.0, 0.0)
        P = -A
        T = eye + P

        # Unrolled log2(C) - 1 steps (exact since A^C == 0)
        if USE_FP16_DOT:
            Ph = P.to(tl.float16)
            P = tl.dot(Ph, Ph)
            T = T + tl.dot(T.to(tl.float16), P.to(tl.float16))
            Ph = P.to(tl.float16)
            P = tl.dot(Ph, Ph)
            T = T + tl.dot(T.to(tl.float16), P.to(tl.float16))
            Ph = P.to(tl.float16)
            P = tl.dot(Ph, Ph)
            T = T + tl.dot(T.to(tl.float16), P.to(tl.float16))
            if C >= 32:
                Ph = P.to(tl.float16)
                P = tl.dot(Ph, Ph)
                T = T + tl.dot(T.to(tl.float16), P.to(tl.float16))
            if C >= 64:
                Ph = P.to(tl.float16)
                P = tl.dot(Ph, Ph)
                T = T + tl.dot(T.to(tl.float16), P.to(tl.float16))
        else:
            P = tl.dot(P, P, input_precision="ieee")
            T = T + tl.dot(T, P, input_precision="ieee")
            P = tl.dot(P, P, input_precision="ieee")
            T = T + tl.dot(T, P, input_precision="ieee")
            P = tl.dot(P, P, input_precision="ieee")
            T = T + tl.dot(T, P, input_precision="ieee")
            if C >= 32:
                P = tl.dot(P, P, input_precision="ieee")
                T = T + tl.dot(T, P, input_precision="ieee")
            if C >= 64:
                P = tl.dot(P, P, input_precision="ieee")
                T = T + tl.dot(T, P, input_precision="ieee")

        tl.store(TINV_ptr + pid * (C * C) + mat_offs, T.to(TINV_ptr.dtype.element_ty))

        # Lower-triangular M = exp(cs_i - cs_j) * QK
        mask_i = offs[:, None] >= offs[None, :]
        diff_M = tl.where(mask_i, cs[:, None] - cs[None, :], 0.0)
        decay_M = tl.where(mask_i, tl.exp(diff_M), 0.0)
        qk = tl.load(QK_ptr + pid * (C * C) + mat_offs).to(tl.float32)
        M = decay_M * qk
        tl.store(M_ptr + pid * (C * C) + mat_offs, M.to(M_ptr.dtype.element_ty))

    @triton.jit
    def _wy_prep_bwd_kernel(
        KK_ptr,
        QK_ptr,
        G_in_ptr,
        B_in_ptr,
        DA_ptr,
        DM_ptr,
        DG_ptr,
        DGP_ptr,
        DDE_ptr,
        DGE_ptr,
        DKK_ptr,
        DQK_ptr,
        DG_in_ptr,
        DB_in_ptr,
        C: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, C)
        mat_offs = offs[:, None] * C + offs[None, :]

        g = tl.load(G_in_ptr + pid * C + offs).to(tl.float32)
        b = tl.load(B_in_ptr + pid * C + offs).to(tl.float32)

        log_g = tl.log(tl.maximum(g, 1e-7))
        cs = tl.cumsum(log_g, axis=0)
        cs_prev = cs - log_g
        cs_last = tl.sum(log_g, axis=0)

        G = tl.exp(cs)
        G_prev = tl.exp(cs_prev)
        d_end = tl.exp(cs_last - cs)
        G_end = tl.exp(cs_last)

        mask_s = offs[:, None] > offs[None, :]
        diff_A = tl.where(mask_s, cs_prev[:, None] - cs[None, :], 0.0)
        decay_A = tl.where(mask_s, tl.exp(diff_A), 0.0)
        kk = tl.load(KK_ptr + pid * (C * C) + mat_offs).to(tl.float32)
        dA = tl.where(mask_s, tl.load(DA_ptr + pid * (C * C) + mat_offs).to(tl.float32), 0.0)

        dKK = dA * b[:, None] * decay_A
        tl.store(DKK_ptr + pid * (C * C) + mat_offs, dKK.to(DKK_ptr.dtype.element_ty))

        db = tl.sum(dA * decay_A * kk, axis=1)
        tl.store(DB_in_ptr + pid * C + offs, db)

        mask_i = offs[:, None] >= offs[None, :]
        diff_M = tl.where(mask_i, cs[:, None] - cs[None, :], 0.0)
        decay_M = tl.where(mask_i, tl.exp(diff_M), 0.0)
        qk = tl.load(QK_ptr + pid * (C * C) + mat_offs).to(tl.float32)
        dM = tl.where(mask_i, tl.load(DM_ptr + pid * (C * C) + mat_offs).to(tl.float32), 0.0)

        dQK = dM * decay_M
        tl.store(DQK_ptr + pid * (C * C) + mat_offs, dQK.to(DQK_ptr.dtype.element_ty))

        # Accumulate gradients into cs and cs_prev
        wA = dA * (b[:, None] * decay_A * kk)
        wM = dM * (decay_M * qk)

        dG_up = tl.load(DG_ptr + pid * C + offs).to(tl.float32)
        dGP_up = tl.load(DGP_ptr + pid * C + offs).to(tl.float32)
        dDE_up = tl.load(DDE_ptr + pid * C + offs).to(tl.float32)
        dGE_up = tl.load(DGE_ptr + pid).to(tl.float32)

        wDE = dDE_up * d_end
        last_extra = tl.sum(wDE, axis=0) + dGE_up * G_end
        is_last = offs == (C - 1)

        d_cs_prev = tl.sum(wA, axis=1) + dGP_up * G_prev
        d_cs = (
            tl.sum(wM, axis=1)
            - tl.sum(wA, axis=0)
            - tl.sum(wM, axis=0)
            + dG_up * G
            - wDE
            + tl.where(is_last, last_extra, 0.0)
        )

        d_cs_total = d_cs + d_cs_prev
        rev_cs = tl.sum(d_cs_total, axis=0) - tl.cumsum(d_cs_total, axis=0) + d_cs_total
        d_log_g = rev_cs - d_cs_prev
        dg = tl.where(g > 1e-7, d_log_g / g, 0.0)
        tl.store(DG_in_ptr + pid * C + offs, dg)


class _TritonWYPrepFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, KK, QK, g, b):
        orig_dtype = KK.dtype
        KK = KK.contiguous()
        QK = QK.contiguous()
        g = g.float().contiguous()
        b = b.float().contiguous()

        B, H, N, C, _ = KK.shape
        BHN = B * H * N

        T_inv = torch.empty_like(KK)
        M = torch.empty_like(QK)
        G = torch.empty((B, H, N, C), device=KK.device, dtype=torch.float32)
        G_prev = torch.empty((B, H, N, C), device=KK.device, dtype=torch.float32)
        d_end = torch.empty((B, H, N, C), device=KK.device, dtype=torch.float32)
        G_end = torch.empty((B, H, N), device=KK.device, dtype=torch.float32)

        use_fp16_dot = orig_dtype == torch.float16
        _wy_prep_fwd_kernel[(BHN,)](
            KK, QK, g, b,
            T_inv, M, G, G_prev, d_end, G_end,
            C=C,
            USE_FP16_DOT=use_fp16_dot,
            num_warps=4,
            num_stages=1,
        )

        ctx.save_for_backward(KK, QK, g, b, T_inv)
        return T_inv, M, G, G_prev, d_end, G_end

    @staticmethod
    def backward(ctx, dT_inv, dM, dG, dG_prev, dd_end, dG_end):
        KK, QK, g, b, T_inv = ctx.saved_tensors
        B, H, N, C, _ = KK.shape
        BHN = B * H * N

        if dT_inv is None:
            dA = torch.zeros_like(KK)
        else:
            T_t = T_inv.transpose(-1, -2)
            dA = -torch.matmul(torch.matmul(T_t, dT_inv.to(T_inv.dtype)), T_t).contiguous()

        dM = torch.zeros_like(QK) if dM is None else dM.to(QK.dtype).contiguous()
        dG = torch.zeros_like(g) if dG is None else dG.float().contiguous()
        dG_prev = torch.zeros_like(g) if dG_prev is None else dG_prev.float().contiguous()
        dd_end = torch.zeros_like(g) if dd_end is None else dd_end.float().contiguous()
        dG_end = (
            torch.zeros((B, H, N), device=KK.device, dtype=torch.float32)
            if dG_end is None
            else dG_end.float().contiguous()
        )

        dKK = torch.empty_like(KK)
        dQK = torch.empty_like(QK)
        dg = torch.empty_like(g)
        db = torch.empty_like(b)

        _wy_prep_bwd_kernel[(BHN,)](
            KK, QK, g, b,
            dA, dM, dG, dG_prev, dd_end, dG_end,
            dKK, dQK, dg, db,
            C=C,
            num_warps=4,
            num_stages=1,
        )

        return dKK, dQK, dg, db


def wy_prep_pytorch(KK, QK, g, b):
    """Exact PyTorch reference for WY preparation + triangular inversion."""
    orig_dtype = KK.dtype
    C = KK.shape[-1]
    g_f = g.float()
    b_f = b.float()

    log_g = torch.log(g_f.clamp(min=1e-7))
    cs = torch.cumsum(log_g, dim=-1)
    cs_prev = cs - log_g
    G = torch.exp(cs)
    G_prev = torch.exp(cs_prev)
    d_end = torch.exp(cs[..., -1:] - cs)
    G_end = G[..., -1]

    tril_s = torch.tril(torch.ones(C, C, device=KK.device, dtype=torch.bool), diagonal=-1)
    diff_A = cs_prev.unsqueeze(-1) - cs.unsqueeze(-2)
    decay_A = torch.exp(diff_A.masked_fill(~tril_s, 0.0)).masked_fill(~tril_s, 0.0)
    eye = torch.eye(C, device=KK.device, dtype=torch.float32)
    L = eye + b_f.unsqueeze(-1) * decay_A * KK.float()
    T_inv = torch.linalg.solve_triangular(
        L, eye.expand_as(L), upper=False, unitriangular=True
    ).to(orig_dtype)

    tril_i = torch.tril(torch.ones(C, C, device=KK.device, dtype=torch.bool), diagonal=0)
    diff_M = cs.unsqueeze(-1) - cs.unsqueeze(-2)
    decay_M = torch.exp(diff_M.masked_fill(~tril_i, 0.0)).masked_fill(~tril_i, 0.0)
    M = (decay_M * QK.float()).to(orig_dtype)

    return T_inv, M, G, G_prev, d_end, G_end


def wy_prep(KK, QK, g, b, use_triton: bool = True):
    """Dispatches to fused Triton WY prep kernel on CUDA when eligible, else PyTorch."""
    C = KK.shape[-1]
    if use_triton and can_use_triton_wy(C, KK.device):
        return _TritonWYPrepFn.apply(KK, QK, g, b)
    return wy_prep_pytorch(KK, QK, g, b)
