"""Accuracy of a running server on the MNIST test split from Hugging Face.

uv run --no-project --with pyarrow,pillow,numpy,httpx python scripts/accuracy.py URL test.parquet
"""

import io
import sys

import httpx
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

base_url, path = sys.argv[1:]
rows = pq.read_table(path).to_pylist()
correct = 0
with httpx.Client(base_url=base_url) as client:
    for row in rows:
        pixels = np.asarray(Image.open(io.BytesIO(row["image"]["bytes"]))).ravel().tolist()
        tensor = {"name": "Input3", "shape": [1, 1, 28, 28], "datatype": "FP32", "data": pixels}
        response = client.post("/v2/models/mnist-12/infer", json={"inputs": [tensor]})
        response.raise_for_status()
        correct += int(np.argmax(response.json()["outputs"][0]["data"])) == row["label"]
print(f"accuracy {correct / len(rows):.4f} on {len(rows)} images")
