import math
import os

import torch

from transformer_baseline.config import parse_args
from transformer_baseline.data.shakespeare import get_shakespeare_data
from transformer_baseline.data.vocab import build_vocab
from transformer_baseline.model.sizing import find_d_model
from transformer_baseline.model.transformer_lm import TransformerBaselineLM
from transformer_baseline.training.loop import train_model
from transformer_baseline.utils.metrics import tokens_per_second


DEFAULT_SAVE_DIR = "checkpoints/transformer_baseline"
DRIVE_SAVE_DIR = "/content/drive/MyDrive/transformer_baseline"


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
    stoi, _ = build_vocab(text)
    vocab_size = len(stoi)

    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    transformer_builder = lambda vocab, d, depth, heads: TransformerBaselineLM(
        vocab,
        dim=d,
        depth=depth,
        num_heads=heads,
        block_size=args.block_size,
    )

    transformer_d, transformer_p = find_d_model(
        args.target_params,
        transformer_builder,
        args.heads,
        args.depth,
        vocab_size,
    )

    transformer = transformer_builder(
        vocab_size,
        transformer_d,
        args.depth,
        args.heads,
    ).to(device)

    print("=== PARAM MATCH ===")
    print(f"target={args.target_params} params")
    print(f"Transformer d_model={transformer_d} params={transformer_p}")

    transformer_opt = torch.optim.AdamW(transformer.parameters(), lr=args.lr)
    transformer_sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        transformer_opt,
        factor=0.5,
        patience=2,
    )

    print("\n=== TRAIN TRANSFORMER BASELINE ===")
    transformer_val, transformer_peak = train_model(
        transformer,
        transformer_opt,
        transformer_sched,
        train_data,
        val_data,
        args,
        device,
    )

    transformer_tps = tokens_per_second(
        transformer,
        device,
        args.block_size,
        args.gen_tokens,
    )

    print("\n=== SUMMARY ===")
    if device == "cuda":
        print("PeakMem(MB) = VRAM max allocated during training")
    else:
        print("PeakMem(MB) = RSS (CPU) sampled during training")

    print("Model | Params | PPL | PeakMem(MB) | Tokens/s")
    print("----- | ------ | --- | ----------- | --------")
    print(
        "Transformer | {:7d} | {:5.2f} | {:11.2f} | {:8.2f}".format(
            transformer_p,
            math.exp(min(20, transformer_val)),
            transformer_peak,
            transformer_tps,
        )
    )


if __name__ == "__main__":
    main()
