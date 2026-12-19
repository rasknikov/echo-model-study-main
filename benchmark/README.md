# Benchmarks

Synthetic stress benchmarks for comparing the ECHO and Transformer baseline modules.

The benchmark uses the project modules directly:

- `echo.model.attention.MultiFreqResonantAttention`
- `echo.model.block.EchoBlock`
- `transformer_baseline.model.attention.CausalSelfAttention`
- `transformer_baseline.model.block.TransformerBlock`

Run a quick CPU smoke benchmark:

```powershell
python -m benchmark.echo_vs_transformer_stress --contexts 8,16 --dim 32 --heads 4 --depth 1 --batch-size 1 --warmup 0 --reps 1 --device cpu
```

Run a larger stress benchmark:

```powershell
python -m benchmark.echo_vs_transformer_stress --contexts 512,1024,2048,4096,8192 --dim 176 --heads 4 --depth 4 --batch-size 2 --device cuda
```

Variants:

- `echo_attention`
- `transformer_attention`
- `echo_block`
- `transformer_block`

