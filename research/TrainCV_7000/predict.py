"""Compare the three selected models on one image using CPU inference."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from evaluate import read, restore
from networks import DISPLAY, input_tensor
from prepare import ROOT, load_split, resize


@torch.inference_mode()
def main(args):
    torch.set_num_threads(6)
    classes = load_split()["classes"]
    with Image.open(args.image) as image:
        x = input_tensor(np.array(resize(image))[None])
    for name, title in DISPLAY.items():
        stage = read(args.runs / name / "selection.json")["selected"]
        model = restore(args.runs, name, stage, classes)
        ranks = model(x)[0].topk(3).indices.tolist()
        print(title)
        for i, k in enumerate(ranks):
            print(f"  {i + 1}. {classes[k]}")


if __name__ == "__main__":
    from prepare import VARIANT
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--runs", type=Path, default=ROOT / ("runs_" + VARIANT))
    main(parser.parse_args())
