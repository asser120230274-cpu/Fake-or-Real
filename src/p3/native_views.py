"""Restore the original center crops for the team evaluation, without resizing."""

import csv
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from fetch import BASE, INDEX, ROOT, sha
from PIL import Image

NATIVE = ROOT / "data/e5_native"


def crop(row):
    dst = NATIVE / row["path"]
    if not dst.resolve().is_relative_to(NATIVE.resolve()) or not row["url"].startswith(
        BASE
    ):
        raise ValueError("Unknown path or source")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / "photo.png"
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "4",
                "--retry-delay",
                "2",
                "--max-time",
                "260",
                "-o",
                str(local),
                row["url"],
            ],
            check=True,
        )
        if sha(local.read_bytes()) != row["source_sha256"]:
            raise ValueError("Checksum mismatch: " + row["path"])
        with Image.open(local) as im:
            w, h = im.size
            if (w, h) != (int(row["width"]), int(row["height"])) or min(w, h) < 224:
                raise ValueError("Unexpected source dimensions")
            # Match PIL input to torchvision.transforms.CenterCrop(224).
            x, y = round((w - 224) / 2), round((h - 224) / 2)
            view = im.convert("RGB").crop((x, y, x + 224, y + 224))
            view.save(dst)
    return row["path"], sha(view.tobytes())


def build():
    rows = list(csv.DictReader(INDEX.open()))
    manifest = NATIVE / "pixels.csv"
    existing = {}
    if manifest.exists():
        for r in csv.DictReader(manifest.open()):
            path = NATIVE / r["path"]
            if (
                path.exists()
                and sha(Image.open(path).convert("RGB").tobytes()) == r["digest"]
            ):
                existing[r["path"]] = r["digest"]
    remaining = [r for r in rows if r["path"] not in existing]
    with ThreadPoolExecutor(max_workers=5) as pool:
        tasks = {pool.submit(crop, r): r["path"] for r in remaining}
        for job in as_completed(tasks):
            try:
                name, digest = job.result()
            except (ValueError, OSError, subprocess.CalledProcessError) as error:
                print("Failed", tasks[job], error, flush=True)
                continue
            existing[name] = digest
            with manifest.open("w", newline="") as f:
                out = csv.writer(f)
                out.writerow(["path", "digest"])
                out.writerows(sorted(existing.items()))
            if len(existing) % 10 == 0:
                print(len(existing), "crops verified", flush=True)
    if len(existing) != 100 or len(set(existing.values())) != 100:
        raise RuntimeError(
            "Missing or duplicate crops. Repeat to retry missing downloads."
        )
    print("Verified 100 source hashes and unique crops.")


if __name__ == "__main__":
    build()
