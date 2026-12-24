"""Build reusable OpenAI CLIP ViT-L/14 features. No training."""

import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from fetch import DATA, INDEX, sha
from PIL import Image
from PIL import __version__ as pillow_version

MODEL_SHA = "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836"
COMMIT = "030495aea3300a8b54c0ec37ec7fe1dd7e63c619"
CACHE = DATA / "clip_features.npz"
MEAN = [0.48145466, 0.4578275, 0.40821073]
STD = [0.26862954, 0.26130258, 0.27577711]


def get_visual(upstream, weights):
    with weights.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != MODEL_SHA:
            raise ValueError("Expected the original OpenAI ViT-L/14 archive")
    file = upstream / "models/clip/model.py"
    if (
        sha(file.read_bytes())
        != "c071d011e92226f1ca0a6f7c5098d8d7d08eadc7d6db125a81b52fc234b1ec59"
    ):
        raise ValueError("Use the upstream commit " + COMMIT)
    spec = importlib.util.spec_from_file_location("ufd_model", file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    source = torch.jit.load(str(weights), map_location="cpu")
    # Build the exact upstream visual encoder, leaving out the text model.
    with torch.device("meta"):
        visual = mod.VisionTransformer(224, 14, 1024, 24, 16, 768)
    visual.load_state_dict(source.visual.state_dict(), strict=True, assign=True)
    del source
    return visual.float().eval()


def input_tensor(rows, small):
    arrays = []
    for r in rows:
        with Image.open(DATA / r["path"]) as src:
            image = src.convert("RGB")
        if sha(image.tobytes()) != r["rgb_sha256"]:
            raise ValueError(r["path"])
        if small:
            image = image.resize((32, 32), Image.Resampling.BICUBIC).resize(
                (224, 224), Image.Resampling.BICUBIC
            )
        arrays.append(np.asarray(image))
    x = torch.from_numpy(np.stack(arrays)).float() / 255
    return (
        ((x - torch.tensor(MEAN)) / torch.tensor(STD)).permute(0, 3, 1, 2).contiguous()
    )


def run(args):
    rows = list(csv.DictReader(INDEX.open()))
    if len(rows) != 100 or CACHE.exists():
        raise ValueError("Check manifest size or move the existing feature cache.")
    torch.set_num_threads(args.threads)
    visual = get_visual(args.upstream, args.weights).to(args.device)
    features = {}
    with torch.inference_mode():
        for name in ["primary", "small32"]:
            x = input_tensor(rows, name == "small32")
            parts = []
            for i, batch in enumerate(x.split(args.batch)):
                parts.append(visual(batch.to(args.device)).cpu())
                if i % 5 == 0:
                    print(
                        name, i * args.batch + len(batch), "of", len(rows), flush=True
                    )
            features[name] = torch.cat(parts).numpy()
            if not np.isfinite(features[name]).all():
                raise FloatingPointError(name)
    meta = dict(
        encoder="OpenAI CLIP ViT-L/14",
        model_sha256=MODEL_SHA,
        upstream=COMMIT,
        preprocessing="RGB, bicubic short side 224, center crop, CLIP mean and std",
        control="same crop to 32 and back to 224, bicubic, no JPEG",
        torch=str(torch.__version__),
        pillow=pillow_version,
        device=args.device,
    )
    np.savez(
        CACHE,
        paths=[r["path"] for r in rows],
        digests=[r["rgb_sha256"] for r in rows],
        metadata=json.dumps(meta),
        **features,
    )
    print(CACHE, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("upstream", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    run(p.parse_args())
