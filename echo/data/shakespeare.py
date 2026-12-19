import os
import urllib.request


def get_shakespeare_data(path, download=True):
    if not os.path.exists(path):
        if not download:
            raise FileNotFoundError(path)
        print("Downloading Tiny Shakespeare...")
        url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        urllib.request.urlretrieve(url, path)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()
