"""
Reusable Real-vs-AI-Generated Image Detector inference script.

Usage examples:
    python src/inference.py --input path/to/image.png --ckpt checkpoints/our_lc_40k_aug.pth
    python src/inference.py --input path/to/folder --ckpt checkpoints/our_lc_40k_aug.pth --output preds.csv
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image

from model import get_eval_transform, load_clip_detector

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def collect_image_paths(input_path: str | Path) -> list[Path]:
    p = Path(input_path)
    if p.is_file():
        return [p]
    if p.is_dir():
        return sorted([f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in IMG_EXTS])
    raise FileNotFoundError(f"Input path does not exist: {p}")


@torch.no_grad()
def predict_images(
    image_paths: list[Path],
    ckpt_path: str | Path,
    official_repo_path: str | Path = "/content/UniversalFakeDetect",
    batch_size: int = 32,
    threshold: float = 0.5,
    device: str | None = None,
) -> pd.DataFrame:
    """Run batched inference on a list of image paths and return a predictions DataFrame."""
    model, dev = load_clip_detector(ckpt_path, official_repo_path=official_repo_path, device=device)
    transform = get_eval_transform(224)

    all_scores = []
    for i in range(0, len(image_paths), batch_size):
        chunk = image_paths[i:i + batch_size]
        tensors = []
        for img_p in chunk:
            with Image.open(img_p) as im:
                tensors.append(transform(im.convert("RGB")))
        batch = torch.stack(tensors).to(dev)
        logits = model(batch).flatten()
        scores = torch.sigmoid(logits).cpu().numpy()
        all_scores.append(scores)

    scores_np = np.concatenate(all_scores) if all_scores else np.array([], dtype=np.float32)
    preds_np = (scores_np >= threshold).astype(int)

    return pd.DataFrame({
        "file_path": [str(p) for p in image_paths],
        "fake_probability": np.round(scores_np, 6),
        "predicted_label": preds_np,
        "prediction": ["FAKE" if x == 1 else "REAL" for x in preds_np],
    })


def main():
    parser = argparse.ArgumentParser(description="Real vs. AI-Generated Image Detection Inference")
    parser.add_argument("--input", required=True, help="Path to an image file or folder of images")
    parser.add_argument("--ckpt", required=True, help="Path to linear classifier .pth checkpoint")
    parser.add_argument("--official_repo", default="/content/UniversalFakeDetect", help="Path to UniversalFakeDetect repo")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", default=None, help="Optional CSV output path")
    args = parser.parse_args()

    paths = collect_image_paths(args.input)
    if not paths:
        raise RuntimeError(f"No images found under {args.input}")

    df = predict_images(
        paths,
        ckpt_path=args.ckpt,
        official_repo_path=args.official_repo,
        batch_size=args.batch_size,
        threshold=args.threshold,
    )
    print(df.to_string(index=False))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.output, index=False)
        print(f"\nSaved predictions to {args.output}")


if __name__ == "__main__":
    main()
