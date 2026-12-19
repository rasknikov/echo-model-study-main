import os
import csv

def log_row(path, row):
    exists = os.path.exists(path)

    with open(path, "a", newline="") as f:
        writer = csv.writer(f)

        if not exists:
            writer.writerow(["iter", "train_loss", "val_loss", "ppl", "lr", "elapsed_s"])

        writer.writerow(row)