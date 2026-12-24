"""
Low-VRAM Training Utilities for Echo (Zero Quality Loss):
  1. `chunked_ffn_forward`: runs any token-wise FFN (SwiGLU, PIP-FFN, GELU) in
     small token windows with selective recomputation so FFN activation VRAM
     stays O(1) even at T = 16K-64K.
  2. `chunked_cross_entropy`: computes exact lm_head + cross-entropy loss in
     slices of `chunk_tokens` without ever materializing the full (B, T, V)
     logits tensor in VRAM (Cut Cross-Entropy style).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint


def chunked_ffn_forward(
    ffn: nn.Module,
    norm: nn.Module,
    x: torch.Tensor,
    chunk_tokens: int = 1024,
) -> torch.Tensor:
    """Applies `norm` + `ffn` in token slices with recomputation during training."""
    T = x.shape[1]
    if T <= chunk_tokens or not (x.requires_grad and torch.is_grad_enabled()):
        return ffn(norm(x))

    def _fn(x_slice: torch.Tensor) -> torch.Tensor:
        return ffn(norm(x_slice))

    outs = []
    for start in range(0, T, chunk_tokens):
        x_s = x[:, start : start + chunk_tokens, :]
        outs.append(grad_checkpoint(_fn, x_s, use_reentrant=False))
    return torch.cat(outs, dim=1)


def chunked_cross_entropy(
    hidden: torch.Tensor,
    lm_head: nn.Linear,
    targets: torch.Tensor,
    chunk_tokens: int = 512,
    ignore_index: int = -100,
) -> torch.Tensor:
    """
    Exact cross-entropy loss over (B, T, D) hidden states without materializing
    the full (B, T, vocab_size) logits tensor in VRAM.
    """
    B, T, D = hidden.shape
    flat_h = hidden.reshape(B * T, D)
    flat_y = targets.reshape(B * T)
    valid_count = (flat_y != ignore_index).sum().clamp(min=1)

    if B * T <= chunk_tokens:
        logits = lm_head(flat_h)
        return F.cross_entropy(logits.float(), flat_y, ignore_index=ignore_index)

    def _slice_loss(h_s: torch.Tensor, y_s: torch.Tensor) -> torch.Tensor:
        logits_s = lm_head(h_s)
        return F.cross_entropy(
            logits_s.float(), y_s, ignore_index=ignore_index, reduction="sum"
        )

    total_loss = hidden.new_zeros((), dtype=torch.float32)
    use_ckpt = hidden.requires_grad and torch.is_grad_enabled()
    for start in range(0, B * T, chunk_tokens):
        h_s = flat_h[start : start + chunk_tokens]
        y_s = flat_y[start : start + chunk_tokens]
        if use_ckpt:
            loss_s = grad_checkpoint(_slice_loss, h_s, y_s, use_reentrant=False)
        else:
            loss_s = _slice_loss(h_s, y_s)
        total_loss = total_loss + loss_s

    return total_loss / valid_count.to(total_loss.dtype)
