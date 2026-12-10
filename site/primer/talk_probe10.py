"""Ten probe tiles for the talk's result slides: the first CIFAR-10 test image of each class (all are among the
2,000 probe images, which are the first 2,000 of test_batch), one 32 px row in class order.
Writes site/assets/talk/probe10.png and probe10.json.  Run: uv run --with numpy --with pillow python site/primer/talk_probe10.py"""
import json, pathlib, pickle
import numpy as np
from PIL import Image
SRC = pathlib.Path.home() / "Programming/AdditivityAndCellsProbe/data/cifar10/cifar-10-batches-py/test_batch"
OUT = pathlib.Path(__file__).resolve().parents[1] / "assets/talk"
C10 = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
d = pickle.load(open(SRC, "rb"), encoding="bytes")
X, y = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1), np.array(d[b"labels"])
idx = [int(np.flatnonzero(y == c)[0]) for c in range(10)]
assert max(idx) < 2000
Image.fromarray(np.concatenate([X[i] for i in idx], axis=1)).save(OUT / "probe10.png")
json.dump({"tile": 32, "classes": C10, "test_index": idx, "source": "CIFAR-10 test_batch, first image of each class"}, open(OUT / "probe10.json", "w"))
print(idx)
