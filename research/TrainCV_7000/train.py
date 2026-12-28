"""Fit the same two-stage recipe to the three ImageNet feature extractors."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from networks import WEIGHTS, Network, map_file
from prepare import ROOT, load_split


SEED = 42
STAGES = ("linear", "tune")
PROTOCOL = dict(
    seed=SEED,
    linear_epochs=30,
    tune_epochs=8,
    linear_batch=128,
    tune_batch=32,
    linear_lr=0.002,
    tune_lr=0.00002,
    tune_head_lr=0.0002,
    linear_decay=0.01,
    tune_decay=0.001,
    criterion="weighted_cross_entropy",
    select="validation macro-F1, then lower validation cross-entropy",
)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def save_pt(path, data):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def metrics(y, logits):
    order = logits.topk(3, dim=1).indices
    counts = torch.bincount(y * 24 + order[:, 0], minlength=24**2).reshape(24, 24)
    f1 = (2 * counts.diagonal()).double() / (counts.sum(0) + counts.sum(1)).clamp_min(1)
    return dict(
        n=len(y),
        correct=int(counts.trace()),
        accuracy=int(counts.trace()) / len(y),
        macro_f1=f1.mean().item(),
        top3=int((order == y[:, None]).any(dim=1).sum()) / len(y),
        loss=F.cross_entropy(logits, y).item(),
    )


def ranking(row):
    return row["macro_f1"], -row["loss"]


def map_batch(store, indices):
    return torch.from_numpy(store[indices]).permute(0, 3, 1, 2)


@torch.no_grad()
def pool_all(net, store):
    return torch.cat(
        [
            net.feature(map_batch(store, np.arange(i, min(i + 48, len(store)))))
            for i in range(0, len(store), 48)
        ]
    )


def labels(rows, classes):
    return torch.tensor([classes.index(r["series"]) for r in rows])


def run(name, split, cache, out):
    folder = out / name
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "selection.json").exists():
        print("Already completed:", name, flush=True)
        return
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    classes = split["classes"]
    parts = split["parts"]
    train, val = parts["train"], parts["val"]
    y = labels(train, classes)
    vy = labels(val, classes)
    files = [
        map_file(cache, name, part, parts[part], view)
        for part, view in (("train", 0), ("train", 1), ("val", 0))
    ]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f"Run networks.py first: {path}")
    maps = [np.load(p, mmap_mode="r") for p in files]
    elapsed_start = time.perf_counter()
    net = Network(name, pretrained=True)
    print(name, "pooling maps", flush=True)
    train0, train1, validated = [pool_all(net, m) for m in maps]
    net.center.copy_(train0.mean(0))
    net.scale.copy_(train0.std(0).clamp_min(1e-3))
    feat = torch.cat([train0, train1])
    target = y.repeat(2)
    criterion = nn.CrossEntropyLoss(weight=len(y) / (24 * y.bincount().float()))
    history = []
    best = {}
    for stage in STAGES:
        # eval keeps BatchNorm statistics and stochastic depth fixed. Gradients
        # are enabled for the final block in stage 2, despite evaluation mode.
        net.eval()
        linear = stage == "linear"
        net.last.requires_grad_(not linear)
        if linear:
            optimizer = torch.optim.AdamW(
                net.head.parameters(),
                lr=PROTOCOL["linear_lr"],
                weight_decay=PROTOCOL["linear_decay"],
            )
        else:
            checkpoint = torch.load(
                folder / "linear.pt", map_location="cpu", weights_only=True
            )
            net.load_state_dict(checkpoint["state"])
            optimizer = torch.optim.AdamW(
                [
                    {"params": net.last.parameters(), "lr": PROTOCOL["tune_lr"]},
                    {"params": net.head.parameters(), "lr": PROTOCOL["tune_head_lr"]},
                ],
                weight_decay=PROTOCOL["tune_decay"],
            )
        size = PROTOCOL[f"{stage}_batch"]
        rng = np.random.default_rng(SEED)
        first_view = rng.integers(0, 2, len(train))
        stage_start = time.perf_counter()
        for epoch in range(PROTOCOL[f"{stage}_epochs"]):
            ids = rng.permutation(len(target) if linear else len(y))
            lost = 0.0
            for i in range(0, len(ids), size):
                ix = ids[i : i + size]
                optimizer.zero_grad(set_to_none=True)
                if linear:
                    logits, truth = net.classify(feat[ix]), target[ix]
                else:
                    # Every pair of epochs uses both views once per photo.
                    use_aug = (first_view[ix] + epoch) % 2 == 1
                    batch = maps[0][ix]
                    batch[use_aug] = maps[1][ix[use_aug]]
                    x = torch.from_numpy(batch).permute(0, 3, 1, 2)
                    logits, truth = net.classify(net.feature(x)), y[ix]
                loss = criterion(logits, truth)
                loss.backward()
                optimizer.step()
                lost += loss.item() * len(ix)
            with torch.no_grad():
                z = net.classify(validated if linear else pool_all(net, maps[2]))
                row = dict(
                    stage=stage,
                    epoch=epoch + 1,
                    train_loss=lost / len(ids),
                    seconds=time.perf_counter() - stage_start,
                    **metrics(vy, z),
                )
            if not np.isfinite(row["loss"]):
                raise ValueError(f"{name}: nonfinite validation loss")
            history.append(row)
            if stage not in best or ranking(row) > ranking(best[stage]):
                best[stage] = row
                save_pt(
                    folder / f"{stage}.pt",
                    dict(
                        name=name,
                        state=net.state_dict(),
                        classes=classes,
                        validation=row,
                        seed=SEED,
                    ),
                )
            save(folder / "history.json", history)
            if not linear or (epoch + 1) % 5 == 0:
                print(
                    name,
                    stage,
                    epoch + 1,
                    "val F1",
                    round(row["macro_f1"], 4),
                    "accuracy",
                    round(row["accuracy"], 4),
                    round(row["seconds"], 1),
                    "s",
                    flush=True,
                )
    choice = max(best, key=lambda s: ranking(best[s]))
    save(
        folder / "selection.json",
        dict(
            name=name,
            selected=choice,
            best=best,
            fit_seconds=time.perf_counter() - elapsed_start,
            parameters=sum(p.numel() for p in net.parameters()),
            trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
            extraction_seconds=sum(
                json.loads(p.with_suffix(".json").read_text())["seconds"] for p in files
            ),
        ),
    )


if __name__ == "__main__":
    from prepare import VARIANT
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument("--out", type=Path, default=ROOT / ("runs_" + VARIANT))
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    split = load_split()
    args.out.mkdir(exist_ok=True, parents=True)
    save(args.out / "protocol.json", dict(**PROTOCOL, threads=args.threads))
    for name in WEIGHTS:
        run(name, split, args.cache, args.out)
    entries = [
        json.loads((args.out / n / "selection.json").read_text()) for n in WEIGHTS
    ]
    winner = max(entries, key=lambda v: ranking(v["best"][v["selected"]]))
    save(
        args.out / "winner.json",
        dict(
            name=winner["name"],
            stage=winner["selected"],
            validation=winner["best"][winner["selected"]],
            criterion=PROTOCOL["select"],
        ),
    )
    print("Selected by validation:", winner["name"], winner["selected"], flush=True)
