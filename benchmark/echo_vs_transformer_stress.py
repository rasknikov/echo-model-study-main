import argparse
import csv
import math
import os
import time

import torch
import torch.nn as nn

from echo.model.attention import MultiFreqResonantAttention
from echo.model.attention_v3 import EchoV3HolographicDeltaAttention
from echo.model.block import EchoBlock
from echo.model.echo_v3 import EchoV3Block
from echo.utils.metrics import count_params
from transformer_baseline.model.attention import CausalSelfAttention
from transformer_baseline.model.block import TransformerBlock
from transformer_baseline.model.modern_transformer import (
    ModernCausalSelfAttention,
    ModernTransformerBlock,
)


class ModuleStack(nn.Module):
    def __init__(self, modules):
        super().__init__()
        self.layers = nn.ModuleList(modules)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def parse_contexts(value):
    contexts = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not contexts:
        raise ValueError("at least one context size is required")
    for context in contexts:
        if context <= 0:
            raise ValueError("context sizes must be positive")
    return contexts


def resolve_device(device_arg):
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def reset_peak_memory(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()


def get_peak_memory_mb(device):
    if device.type != "cuda":
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024**2)


def clear_device_cache(device):
    if device.type == "cuda":
        torch.cuda.empty_cache()


def build_model(variant, dim, heads, block_size, depth, permanent_heads=1, chunk_size=32):
    if variant == "echo_attention":
        return MultiFreqResonantAttention(dim, num_heads=heads)
    if variant == "echo_v3_attention":
        return EchoV3HolographicDeltaAttention(
            dim, num_heads=heads, permanent_heads=permanent_heads, chunk_size=chunk_size
        )
    if variant == "transformer_attention":
        return CausalSelfAttention(dim, num_heads=heads, block_size=block_size)
    if variant == "echo_block":
        return ModuleStack([EchoBlock(dim, heads) for _ in range(depth)])
    if variant == "echo_v3_block":
        return ModuleStack(
            [
                EchoV3Block(
                    dim,
                    num_heads=heads,
                    permanent_heads=permanent_heads,
                    chunk_size=chunk_size,
                )
                for _ in range(depth)
            ]
        )
    if variant == "transformer_block":
        return ModuleStack([TransformerBlock(dim, heads, block_size) for _ in range(depth)])
    if variant == "modern_tf_attention":
        return ModernCausalSelfAttention(dim, num_heads=heads)
    if variant == "modern_tf_block":
        return ModuleStack([ModernTransformerBlock(dim, num_heads=heads) for _ in range(depth)])
    raise ValueError(f"unknown benchmark variant: {variant}")


def select_variants(mode):
    if mode == "attention":
        return ["echo_attention", "transformer_attention"]
    if mode == "block":
        return ["echo_block", "transformer_block"]
    if mode == "all":
        return ["echo_attention", "transformer_attention", "echo_block", "transformer_block"]
    if mode == "v3":
        return ["echo_v3_attention", "echo_v3_block"]
    if mode == "all_v3":
        return [
            "echo_attention",
            "echo_v3_attention",
            "transformer_attention",
            "echo_block",
            "echo_v3_block",
            "transformer_block",
        ]
    if mode == "modern":
        return ["echo_v3_attention", "modern_tf_attention", "echo_v3_block", "modern_tf_block"]
    raise ValueError(f"unknown mode: {mode}")


def benchmark_model(model, context_size, batch_size, dim, warmup, reps, device, use_amp=False):
    model.train()
    amp_enabled = bool(use_amp and device.type == "cuda")

    for _ in range(warmup):
        x = torch.randn(batch_size, context_size, dim, device=device)
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            y = model(x)
            loss = y.float().sum()
        loss.backward()
        synchronize(device)

    times = []
    mems = []
    tps_values = []

    for _ in range(reps):
        x = torch.randn(batch_size, context_size, dim, device=device)
        model.zero_grad(set_to_none=True)
        reset_peak_memory(device)
        synchronize(device)

        start = time.perf_counter()
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            y = model(x)
            loss = y.float().sum()
        loss.backward()
        synchronize(device)

        elapsed = time.perf_counter() - start
        mem_mb = get_peak_memory_mb(device)
        tokens_per_second = (batch_size * context_size) / elapsed

        times.append(elapsed)
        mems.append(mem_mb)
        tps_values.append(tokens_per_second)

    times_sorted = sorted(times)
    tps_sorted = sorted(tps_values)
    mid = len(times_sorted) // 2

    return {
        "time_s": times_sorted[mid],
        "mem_mb": max(mems) if mems else 0.0,
        "tokens_s": tps_sorted[mid],
    }


def run_benchmark(args):
    contexts = parse_contexts(args.contexts)
    device = resolve_device(args.device)
    variants = select_variants(args.mode)

    torch.manual_seed(args.seed)

    rows = []
    print(f"device={device}")
    print(f"dim={args.dim} heads={args.heads} batch_size={args.batch_size} depth={args.depth}")
    print("Variant | Context | Params | Time(s) | PeakMem(MB) | Tokens/s | Status")
    print("------- | ------- | ------ | ------- | ----------- | -------- | ------")

    permanent_heads = getattr(args, "permanent_heads", 1)
    chunk_size = getattr(args, "chunk_size", 32)
    use_amp = bool(getattr(args, "amp", False))
    use_compile = bool(getattr(args, "compile", False))

    for context_size in contexts:
        for variant in variants:
            model = None
            try:
                model = build_model(
                    variant,
                    dim=args.dim,
                    heads=args.heads,
                    block_size=context_size,
                    depth=args.depth,
                    permanent_heads=permanent_heads,
                    chunk_size=chunk_size,
                ).to(device)
                params = count_params(model)
                if use_compile:
                    torch._dynamo.reset()
                    model = torch.compile(model, dynamic=False)
                metrics = benchmark_model(
                    model,
                    context_size=context_size,
                    batch_size=args.batch_size,
                    dim=args.dim,
                    warmup=args.warmup,
                    reps=args.reps,
                    device=device,
                    use_amp=use_amp,
                )
                row = {
                    "variant": variant,
                    "context": context_size,
                    "params": params,
                    "time_s": metrics["time_s"],
                    "peak_mem_mb": metrics["mem_mb"],
                    "tokens_s": metrics["tokens_s"],
                    "status": "OK",
                }
            except RuntimeError as exc:
                clear_device_cache(device)
                row = {
                    "variant": variant,
                    "context": context_size,
                    "params": count_params(model) if model is not None else math.nan,
                    "time_s": math.nan,
                    "peak_mem_mb": math.nan,
                    "tokens_s": math.nan,
                    "status": f"RuntimeError: {str(exc).splitlines()[0]}",
                }

            rows.append(row)
            print(
                "{variant:22s} | {context:7d} | {params:7.0f} | {time_s:7.4f} | "
                "{peak_mem_mb:11.1f} | {tokens_s:8.1f} | {status}".format(**row)
            )

            del model
            clear_device_cache(device)

    if args.output_csv:
        output_dir = os.path.dirname(args.output_csv)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "variant",
                    "context",
                    "params",
                    "time_s",
                    "peak_mem_mb",
                    "tokens_s",
                    "status",
                ],
            )
            writer.writeheader()
            writer.writerows(rows)

    return rows


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--contexts", type=str, default="512,1024,2048")
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["all", "attention", "block", "v3", "all_v3", "modern"],
    )
    parser.add_argument("--dim", type=int, default=176)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--permanent-heads", type=int, default=1)
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--amp", action="store_true", help="Enable fp16 autocast on CUDA")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile (Triton/Inductor)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-csv", type=str, default="")
    return parser.parse_args()


def main():
    run_benchmark(parse_args())


if __name__ == "__main__":
    main()

