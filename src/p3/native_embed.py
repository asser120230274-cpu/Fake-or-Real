"""Encode the unscaled 224-pixel center crops once for all four heads."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from embed import MEAN, MODEL_SHA, STD, get_visual
from fetch import INDEX, sha
from native_views import NATIVE
from PIL import Image


def run(upstream, weights):
    data = list(csv.DictReader(INDEX.open()))
    pixels = {
        row["path"]: row["digest"]
        for row in csv.DictReader((NATIVE / "pixels.csv").open())
    }
    paths = [r["path"] for r in data]
    assert len(paths) == 100 and len(set(pixels.values())) == 100
    batch = []
    for path in paths:
        im = Image.open(NATIVE / path).convert("RGB")
        if im.size != (224, 224) or sha(im.tobytes()) != pixels[path]:
            raise ValueError(path)
        batch.append(np.array(im))
    torch.set_num_threads(4)
    net = get_visual(upstream, weights)
    features = []
    with torch.inference_mode():
        for i in range(0, len(batch), 4):
            x = torch.from_numpy(np.stack(batch[i : i + 4])).float() / 255
            x = (
                ((x - torch.tensor(MEAN)) / torch.tensor(STD))
                .permute(0, 3, 1, 2)
                .contiguous()
            )
            features.append(net(x).cpu().numpy())
            if (i + 4) % 20 == 0:
                print(i + 4, "native crops processed", flush=True)
    matrix = np.concatenate(features)
    assert matrix.shape == (100, 768) and np.isfinite(matrix).all()
    np.savez(
        NATIVE / "features.npz",
        x=matrix,
        paths=paths,
        digests=[pixels[p] for p in paths],
        encoder=MODEL_SHA,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("upstream", type=Path)
    p.add_argument("weights", type=Path)
    run(**vars(p.parse_args()))
