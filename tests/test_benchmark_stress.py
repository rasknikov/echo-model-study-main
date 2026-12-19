from argparse import Namespace


def test_parse_contexts():
    from benchmark.echo_vs_transformer_stress import parse_contexts

    assert parse_contexts("4,8,16") == [4, 8, 16]


def test_benchmark_smoke_runs_all_variants():
    from benchmark.echo_vs_transformer_stress import run_benchmark

    args = Namespace(
        contexts="4",
        mode="all",
        dim=16,
        heads=4,
        depth=1,
        batch_size=1,
        warmup=0,
        reps=1,
        device="cpu",
        seed=42,
        output_csv="",
    )

    rows = run_benchmark(args)

    assert len(rows) == 4
    assert {row["variant"] for row in rows} == {
        "echo_attention",
        "transformer_attention",
        "echo_block",
        "transformer_block",
    }
    assert all(row["status"] == "OK" for row in rows)

