"""
Periodic in-context Needle-in-a-Haystack (NIAH) probe for language models.

Constructs natural-language haystacks from `data` (e.g. validation split),
plants a short unique key+value span in the first quarter of the context,
repeats the key at the end of the sequence, and evaluates whether the model
retrieves the exact value token.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.no_grad()
def evaluate_in_context_niah(
    model: torch.nn.Module,
    data: torch.Tensor,
    seq_len: int = 256,
    batch_size: int = 16,
    key_len: int = 4,
    device: str | torch.device = "cpu",
    seed: int | None = 1234,
) -> dict[str, float]:
    """
    Evaluate long-range in-context recall on natural-language haystacks.

    Returns:
        {"acc": top-1 accuracy in [0, 100], "loss": cross-entropy on target token}
    """
    was_training = model.training
    model.eval()

    n_tokens = len(data)
    min_len = key_len + 2
    if seq_len < min_len * 2:
        raise ValueError(f"seq_len ({seq_len}) must be at least {min_len * 2}")
    if n_tokens <= seq_len + key_len + 2:
        raise ValueError("data is too short for the requested seq_len")

    gen = torch.Generator()
    if seed is not None:
        gen.manual_seed(seed)

    starts = torch.randint(0, n_tokens - seq_len - 1, (batch_size,), generator=gen)
    needle_starts = torch.randint(0, n_tokens - key_len - 2, (batch_size,), generator=gen)
    quarter = max(key_len + 1, seq_len // 4)
    insert_pos = torch.randint(0, max(1, quarter - key_len - 1), (batch_size,), generator=gen)

    x = torch.empty((batch_size, seq_len), dtype=torch.long)
    targets = torch.empty((batch_size,), dtype=torch.long)

    for b in range(batch_size):
        s = int(starts[b].item())
        ns = int(needle_starts[b].item())
        pos = int(insert_pos[b].item())

        seq = data[s : s + seq_len].clone()
        needle = data[ns : ns + key_len + 1]  # [k_0, ..., k_{L-1}, v]
        seq[pos : pos + key_len + 1] = needle
        # Place the query cue [k_0, ..., k_{L-1}] at the very end of the sequence
        seq[seq_len - key_len : seq_len] = needle[:key_len]

        x[b] = seq
        targets[b] = needle[key_len]

    x = x.to(device)
    targets = targets.to(device)

    logits = model(x)  # (B, seq_len, vocab)
    last_logits = logits[:, -1, :]
    loss = float(F.cross_entropy(last_logits, targets).item())
    acc = float((last_logits.argmax(dim=-1) == targets).float().mean().item()) * 100.0

    if was_training:
        model.train()

    return {"acc": acc, "loss": loss}
