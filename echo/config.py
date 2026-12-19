import argparse

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, default="input.txt")
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--save-dir", type=str, default="")

    parser.add_argument("--model-version", type=str, default="v2", choices=["v2", "v3"])
    parser.add_argument("--target-params", type=int, default=1500000)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--gamma-min", type=float, default=0.5)
    parser.add_argument("--gamma-max", type=float, default=0.99)
    parser.add_argument("--gamma-list", type=str, default="")
    parser.add_argument("--permanent-heads", type=int, default=1)
    parser.add_argument("--chunk-size", type=int, default=32)

    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--max-iters", type=int, default=2000)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-iters", type=int, default=5)
    parser.add_argument("--niah-eval", action="store_true")
    parser.add_argument("--niah-seq-len", type=int, default=256)
    parser.add_argument("--niah-batches", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--early-stop-patience", type=int, default=4)
    parser.add_argument("--min-delta", type=float, default=1e-4)

    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gen-tokens", type=int, default=256)
    args, unknown = parser.parse_known_args()

    return args