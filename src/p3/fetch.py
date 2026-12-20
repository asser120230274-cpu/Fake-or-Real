"""Restore the exact 50-pair sample using the pinned manifest. No access tokens."""

import csv
import hashlib
import io
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "results/p3/sources.csv"
DATA = ROOT / "data/e5"
BASE = "https://huggingface.co/datasets/Irma-5/Synthbuster_compressed/resolve/1700f49972824b70c21eaf32fdb83ebc1989e134/orig/"


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def fetch(row):
    path = DATA / row["path"]
    if not path.resolve().is_relative_to(DATA.resolve()) or not row["url"].startswith(
        BASE
    ):
        raise ValueError("Unexpected manifest entry")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with Image.open(path) as image:
            rgb_sha = sha(image.convert("RGB").tobytes())
        if row.get("rgb_sha256") == rgb_sha:
            return row
        raise ValueError(f"Existing image differs: {path}")
    with tempfile.TemporaryDirectory() as folder:
        local = Path(folder) / "source.png"
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "--max-time",
                "240",
                "-o",
                str(local),
                row["url"],
            ],
            check=True,
        )
        blob = local.read_bytes()
    if row.get("source_sha256") and sha(blob) != row["source_sha256"]:
        raise ValueError("Source checksum mismatch: " + row["url"])
    with Image.open(io.BytesIO(blob)) as src:
        w, h = src.size
        # Match torchvision Resize(224, BICUBIC) then CenterCrop(224).
        img = ImageOps.exif_transpose(src).convert("RGB")
        a, b = img.size
        size = (224, int(224 * b / a)) if a <= b else (int(224 * a / b), 224)
        resized = img.resize(size, Image.Resampling.BICUBIC)
        x, y = [round((n - 224) / 2) for n in size]
        thumb = resized.crop((x, y, x + 224, y + 224))
    digest = sha(thumb.tobytes())
    if row.get("rgb_sha256") and row["rgb_sha256"] != digest:
        raise ValueError("RGB checksum mismatch. Check the Pillow version.")
    row.update(width=w, height=h, source_sha256=sha(blob), rgb_sha256=digest)
    thumb.save(path)
    return row


def download(rows):
    done = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        tasks = {pool.submit(fetch, r): r for r in rows}
        for f in as_completed(tasks):
            try:
                done.append(f.result())
                if len(done) % 10 == 0:
                    print(len(done), "verified", flush=True)
            except (OSError, ValueError, subprocess.CalledProcessError) as e:
                print(tasks[f]["path"], e, file=sys.stderr, flush=True)
    if len(done) != 100 or len({r["rgb_sha256"] for r in done}) != 100:
        raise RuntimeError("Incomplete data or duplicate pixels")
    return sorted(done, key=lambda r: r["path"])


if __name__ == "__main__":
    with INDEX.open(encoding="utf8") as f:
        download(list(csv.DictReader(f)))
