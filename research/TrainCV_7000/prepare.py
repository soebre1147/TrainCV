"""Verify split membership and cache RGB tensors without changing the source files."""

import argparse
import hashlib
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
from verify_dataset import check_split

VARIANT = os.environ.get("TRAINCV_VARIANT", "expanded")
SPLIT_FILE = ROOT / {"expanded": "clean.json", "strict5": "strict5.json"}[VARIANT]


def load_split():
    split = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    report = json.loads((ROOT / "quality/report.json").read_text(encoding="utf-8"))
    check_split(split, report)
    if split["variant"] != VARIANT:
        raise ValueError("Unexpected split")
    return split


def resize(image):
    photo = ImageOps.exif_transpose(image).convert("RGB")
    side = max(photo.size)
    square = Image.new("RGB", (side, side), (124, 116, 104))
    square.paste(photo, ((side - photo.width) // 2, (side - photo.height) // 2))
    return square.resize((224, 224), Image.Resampling.BILINEAR)


def signature(rows):
    return hashlib.sha256("".join(r["sha256"] for r in rows).encode()).hexdigest()[:16]


def cache_file(folder, part, rows):
    return folder / f"{part}_{signature(rows)}.npy"


def prepare(folder, data, parts):
    folder.mkdir(exist_ok=True, parents=True)
    data = data.resolve()

    def decode(row):
        source = (data / row["path"]).resolve()
        if not source.is_relative_to(data):
            raise ValueError(f"Invalid source {source}")
        blob = source.read_bytes()
        if hashlib.sha256(blob).hexdigest() != row["sha256"]:
            raise ValueError(f"Hash mismatch {source}")
        with Image.open(io.BytesIO(blob)) as img:
            return np.asarray(resize(img))

    with ThreadPoolExecutor(max_workers=4) as pool:
        for part in ("train", "val", "test"):
            rows = parts[part]
            output = cache_file(folder, part, rows)
            if output.exists():
                print("Already prepared", part, flush=True)
                continue
            temp = output.with_suffix(".tmp")
            arr = np.lib.format.open_memmap(
                temp, mode="w+", dtype=np.uint8, shape=(len(rows), 224, 224, 3)
            )
            for start in range(0, len(rows), 120):
                group = rows[start : start + 120]
                arr[start : start + len(group)] = np.stack(
                    list(pool.map(decode, group))
                )
                print(part, start + len(group), "/", len(rows), flush=True)
            arr.flush()
            del arr
            os.replace(temp, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    args = parser.parse_args()
    prepare(args.cache, args.data, load_split()["parts"])
