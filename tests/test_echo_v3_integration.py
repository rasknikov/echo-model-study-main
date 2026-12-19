"""
Integration tests for Echo v3 in the main training loop (with periodic NIAH eval)
and the Echo vs Transformer stress benchmark.
"""

import csv
import os
import tempfile
from argparse import Namespace

import torch

from benchmark.echo_vs_transformer_stress import run_benchmark
from echo.model.echo_v3 import EchoV3LLM
from echo.model.sizing import find_d_model
from echo.training.loop import train_model
from echo.utils.niah_eval import evaluate_in_context_niah


def test_echo_v3_sizing_and_training_loop_with_niah():
    torch.manual_seed(0)
    vocab_size = 65
    builder = lambda v, d, depth, heads: EchoV3LLM(
        v, dim=d, depth=depth, num_heads=heads, permanent_heads=1, chunk_size=16
    )
    dim, params = find_d_model(50_000, builder, heads=4, depth=2, vocab_size=vocab_size)
    assert dim > 0 and params > 0

    model = builder(vocab_size, dim, 2, 4)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)

    train_data = torch.randint(0, vocab_size, (600,))
    val_data = torch.randint(0, vocab_size, (600,))

    with tempfile.TemporaryDirectory() as tmpdir:
        args = Namespace(
            model_version="v3",
            save_dir=tmpdir,
            block_size=32,
            batch_size=4,
            max_iters=3,
            eval_interval=2,
            eval_iters=2,
            grad_clip=1.0,
            early_stop_patience=4,
            min_delta=1e-4,
            niah_eval=True,
            niah_seq_len=64,
            niah_batches=4,
        )
        best_val, peak_mem = train_model(model, opt, sched, train_data, val_data, args, "cpu")
        assert best_val < float("inf")
        assert peak_mem >= 0.0

        log_path = os.path.join(tmpdir, "echo_v3_log.csv")
        ckpt_path = os.path.join(tmpdir, "echo_v3_best.pt")
        assert os.path.isfile(log_path)
        assert os.path.isfile(ckpt_path)

        with open(log_path, "r", newline="") as f:
            rows = list(csv.reader(f))
        assert rows[0] == [
            "iter",
            "train_loss",
            "val_loss",
            "ppl",
            "lr",
            "elapsed_s",
            "niah_acc",
            "niah_loss",
        ]
        assert len(rows) >= 2


def test_evaluate_in_context_niah_returns_valid_metrics():
    torch.manual_seed(1)
    model = EchoV3LLM(vocab_size=65, dim=32, depth=1, num_heads=4, permanent_heads=1, chunk_size=16)
    data = torch.randint(0, 65, (500,))
    res = evaluate_in_context_niah(model, data, seq_len=64, batch_size=4, device="cpu")
    assert 0.0 <= res["acc"] <= 100.0
    assert res["loss"] > 0.0


def test_stress_benchmark_includes_echo_v3():
    args = Namespace(
        contexts="16",
        mode="all_v3",
        dim=16,
        heads=4,
        depth=1,
        permanent_heads=1,
        chunk_size=8,
        batch_size=1,
        warmup=0,
        reps=1,
        device="cpu",
        seed=42,
        output_csv="",
    )
    rows = run_benchmark(args)
    assert len(rows) == 6
    assert {row["variant"] for row in rows} == {
        "echo_attention",
        "echo_v3_attention",
        "transformer_attention",
        "echo_block",
        "echo_v3_block",
        "transformer_block",
    }
    assert all(row["status"] == "OK" for row in rows)


if __name__ == "__main__":
    test_echo_v3_sizing_and_training_loop_with_niah()
    test_evaluate_in_context_niah_returns_valid_metrics()
    test_stress_benchmark_includes_echo_v3()
    print("ALL ECHO V3 INTEGRATION TESTS PASSED!")
