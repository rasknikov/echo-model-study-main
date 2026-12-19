import math

import os

import torch

from echo.config import parse_args
from echo.data.shakespeare import get_shakespeare_data
from echo.data.vocab import build_vocab
from echo.model.echo_v2 import EchoV2LLM
from echo.model.echo_v3 import EchoV3LLM
from echo.model.sizing import find_d_model
from echo.training.loop import train_model
from echo.utils.metrics import tokens_per_second


DEFAULT_SAVE_DIR = "checkpoints/echo"
DRIVE_SAVE_DIR = "/content/drive/MyDrive/echo_v2_final"


def resolve_save_dir(args):
    if not args.save_dir:
        if os.path.isdir("/content/drive/MyDrive"):
            args.save_dir = DRIVE_SAVE_DIR
        else:
            args.save_dir = DEFAULT_SAVE_DIR
    return args.save_dir


def main():
    args = parse_args()

    resolve_save_dir(args)
    os.makedirs(args.save_dir, exist_ok=True)
    torch.manual_seed(args.seed)

    text = get_shakespeare_data(args.data_path, download=not args.no_download)
    stoi, itos = build_vocab(text)
    vocab_size = len(stoi)

    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    version = getattr(args, "model_version", "v2")
    if version == "v3":
        echo_builder = lambda vocab, d, depth, heads: EchoV3LLM(
            vocab,
            dim=d,
            depth=depth,
            num_heads=heads,
            permanent_heads=args.permanent_heads,
            chunk_size=args.chunk_size,
        )
    else:
        gamma_list = None
        if args.gamma_list:
            gamma_list = [float(x.strip()) for x in args.gamma_list.split(",") if x.strip()]

        echo_builder = lambda vocab, d, depth, heads: EchoV2LLM(
            vocab,
            dim=d,
            depth=depth,
            num_heads=heads,
            gamma_min=args.gamma_min,
            gamma_max=args.gamma_max,
            gamma_list=gamma_list,
        )

    echo_d, echo_p = find_d_model(
        args.target_params,
        echo_builder,
        args.heads,
        args.depth,
        vocab_size,
    )

    echo = echo_builder(vocab_size, echo_d, args.depth, args.heads).to(device)

    print("=== PARAM MATCH ===")
    print(f"targe={args.target_params} params")
    print(f"ECHO {version} d_model={echo_d} params= {echo_p}")

    echo_opt = torch.optim.AdamW(echo.parameters(), lr=args.lr)
    echo_sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        echo_opt,
        factor=0.5,
        patience=2
    )

    print(f"\n=== TRAIN ECHO {version.upper()} ===")
    echo_val, echo_peak = train_model(
        echo,
        echo_opt,
        echo_sched,
        train_data,
        val_data,
        args,
        device
    )

    echo_tps = tokens_per_second(echo, device, args.block_size, args.gen_tokens)

    print("\n=== SUMMARY ===")
    if device == "cuda":
        print("PeakMem(MB) = VRAM max allocated during training")
    else:
        print("PeakMem(MB) = RSS (CPU) sampled during training")

    print("Model | Params | PPL | PeakMem(MB) | Tokens/s")
    print("----- | ------ | --- | ----------- | --------")
    print(
        "ECHO{} | {:7d} | {:5.2f} | {:11.2f} | {:8.2f}".format(
            version,
            echo_p,
            math.exp(min(20, echo_val)),
            echo_peak,
            echo_tps,
        )
    )

if __name__ == "__main__":
    main()
