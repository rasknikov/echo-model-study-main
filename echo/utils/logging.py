import os
import csv

def log_row(path, row, header=None):
    exists = os.path.exists(path)

    with open(path, "a", newline="") as f:
        writer = csv.writer(f)

        if not exists:
            if header is None:
                header = ["iter", "train_loss", "val_loss", "ppl", "lr", "elapsed_s"]
            writer.writerow(header)

        writer.writerow(row)