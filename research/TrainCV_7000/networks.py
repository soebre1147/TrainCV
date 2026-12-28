"""Split ImageNet networks before the final residual block at 7 x 7."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision import models
from PIL import Image, ImageEnhance

from prepare import ROOT, load_split, cache_file, signature

WEIGHTS = {
    "mobilenet_v3_large": "mobilenet_v3_large-5c1a4163.pth",
    "efficientnet_b0": "efficientnet_b0_rwightman-7f5810bc.pth",
    "resnet18": "resnet18-f37072fd.pth",
}
DISPLAY = {
    "mobilenet_v3_large": "MobileNetV3-Large",
    "efficientnet_b0": "EfficientNet-B0",
    "resnet18": "ResNet18",
}


class Network(nn.Module):
    def __init__(self, name, pretrained=False):
        super().__init__()
        net = getattr(models, name)(weights=None)
        if pretrained:
            path = ROOT / "imagenet" / WEIGHTS[name]
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if not digest.startswith(path.stem.split("-")[-1]):
                raise ValueError(f"Bad weight file: {path}")
            net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        if name == "resnet18":
            self.prefix = nn.Sequential(*list(net.children())[:-3], net.layer4[0])
            self.last = net.layer4[1]
            dim = 512
        else:
            self.prefix = net.features[:-2]
            self.last = net.features[-2:]
            dim = 1280 if name == "efficientnet_b0" else 960
        self.register_buffer("center", torch.zeros(dim))
        self.register_buffer("scale", torch.ones(dim))
        self.head = nn.Linear(dim, 24)
        self.prefix.requires_grad_(False)
        self.eval()
        self.to(memory_format=torch.channels_last)

    def feature(self, maps):
        return self.last(maps).mean((2, 3))

    def classify(self, features):
        return self.head((features - self.center) / self.scale)

    def forward(self, image):
        return self.classify(self.feature(self.prefix(image)))


def input_tensor(batch):
    image = torch.from_numpy(batch).float().div_(255.0)
    image.sub_(torch.tensor([0.485, 0.456, 0.406]))
    image.div_(torch.tensor([0.229, 0.224, 0.225]))
    return image.permute(0, 3, 1, 2)


def augment(rgb, photo_id):
    rng = np.random.default_rng(42 + int(photo_id))
    img = Image.fromarray(rgb)
    img = img.rotate(
        rng.uniform(-2, 2),
        resample=Image.Resampling.BILINEAR,
        translate=tuple(rng.integers(-6, 7, size=2).tolist()),
        fillcolor=(124, 116, 104),
    )
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.85, 1.15))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.85, 1.15))
    return np.asarray(img)


def map_file(cache, name, part, rows, view=0):
    return cache / f"{name}_{part}_{signature(rows)}_{view}_v1.npy"


@torch.inference_mode()
def extract(net, name, part, rows, cache, view):
    target = map_file(cache, name, part, rows, view)
    if target.exists():
        return
    rgb = np.load(cache_file(cache, part, rows), mmap_mode="r")
    temp = target.with_suffix(".tmp")
    start = time.perf_counter()
    for k in range(0, len(rows), 24):
        batch = np.array(rgb[k : k + 24], copy=True)
        if view:
            for idx, photo in enumerate(batch):
                batch[idx] = augment(photo, rows[k + idx]["photo_id"])
        z = net.prefix(input_tensor(batch)).permute(0, 2, 3, 1).contiguous().numpy()
        if k == 0:
            assert z.shape[1:3] == (7, 7)
            maps = np.lib.format.open_memmap(
                temp, "w+", dtype=np.float32, shape=(len(rows), *z.shape[1:])
            )
        maps[k : k + len(z)] = z
        if k % 480 == 0 or k + len(z) == len(rows):
            print(
                name,
                part,
                view,
                k + len(z),
                "/",
                len(rows),
                round(time.perf_counter() - start, 1),
                "s",
                flush=True,
            )
    maps.flush()
    del maps
    temp.replace(target)
    target.with_suffix(".json").write_text(
        json.dumps(
            {
                "seconds": time.perf_counter() - start,
                "count": len(rows),
                "part": part,
                "view": view,
                "network": name,
            }
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    parts = load_split()["parts"]
    for name in WEIGHTS:
        model = Network(name, pretrained=True)
        for part, view in [("train", 0), ("val", 0), ("train", 1)]:
            extract(model, name, part, parts[part], args.cache, view)
        del model
