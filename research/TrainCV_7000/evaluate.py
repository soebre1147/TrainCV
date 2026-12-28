"""Reproduce the two validation scores, then benchmark all six checkpoints."""

import argparse
import csv
import itertools
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torchvision

from networks import WEIGHTS, Network, input_tensor
from prepare import ROOT, load_split, cache_file
from train import STAGES, labels, metrics, save, ranking


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def restore(folder, name, stage, classes):
    checkpoint = torch.load(
        folder / name / (stage + ".pt"), map_location="cpu", weights_only=True
    )
    if checkpoint["name"] != name or classes != checkpoint["classes"]:
        raise ValueError(f"Different weights or label order in {name}")
    net = Network(name)
    net.load_state_dict(checkpoint["state"])
    return net.eval()


def details(y, z, classes):
    outputs = z.argmax(1)
    cm = torch.bincount(y * 24 + outputs, minlength=24**2).reshape(24, 24)
    report = {}
    for i, label in enumerate(classes):
        tp, n, positives = int(cm[i, i]), int(cm[i].sum()), int(cm[:, i].sum())
        report[label] = dict(
            n=n,
            correct=tp,
            precision=tp / max(1, positives),
            recall=tp / n,
            f1=2 * tp / (n + positives),
        )
    return dict(**metrics(y, z), report=report, matrix=cm.tolist())


def bootstrap(rows, truth, predictions):
    # Resample whole vehicle / near-image clusters and preserve paired predictions.
    groups, ix = np.unique([r["group"] for r in rows], return_inverse=True)
    n = len(groups)
    draws = (
        np.random.default_rng(42)
        .multinomial(n, np.full(n, 1 / n), size=5000)
        .astype(np.float32)
    )
    total = draws @ np.bincount(ix).astype(np.float32)
    result = {}
    for name, pred in predictions.items():
        counts = np.zeros((n, 24, 3), dtype=np.float32)
        np.add.at(counts, (ix, truth, 0), 1)
        np.add.at(counts, (ix, pred, 1), 1)
        np.add.at(counts, (ix, truth, 2), (truth == pred).astype(np.float32))
        actual, predicted, tp = (
            (draws @ counts.reshape(n, -1)).reshape(-1, 24, 3).transpose(2, 0, 1)
        )
        result[name] = dict(
            accuracy=100 * tp.sum(1) / total,
            macro_f1=(2 * tp / np.maximum(actual + predicted, 1)).mean(1),
        )
    intervals = {}
    for a, b in itertools.combinations(predictions, 2):
        intervals[a + " minus " + b] = {
            k: np.quantile(result[a][k] - result[b][k], [0.025, 0.975]).tolist()
            for k in ("accuracy", "macro_f1")
        }
    return dict(
        groups=n,
        repetitions=5000,
        seed=42,
        accuracy_unit="percentage points",
        macro_f1_unit="0 to 1",
        ci_95=intervals,
    )


@torch.inference_mode()
def latency(models, rgb):
    images = input_tensor(np.array(rgb[:120], copy=True)).split(1)
    names = list(models)
    for net in models.values():
        for image in images[:12]:
            net(image)
    timings = {name: [] for name in names}
    for i, image in enumerate(images):
        k = i % len(names)
        for name in names[k:] + names[:k]:
            start = time.perf_counter_ns()
            models[name](image)
            timings[name].append((time.perf_counter_ns() - start) / 1e6)
    return {
        name: dict(
            median_ms=float(np.median(v)), p95_ms=float(np.quantile(v, 0.95)), raw_ms=v
        )
        for name, v in timings.items()
    }


@torch.inference_mode()
def main(args):
    torch.set_num_threads(args.threads)
    root = args.runs
    result = root / "results"
    result.mkdir(exist_ok=True)
    split = load_split()
    classes = split["classes"]
    parts = split["parts"]
    winner = read(root / "winner.json")
    choices = {n: read(root / n / "selection.json") for n in WEIGHTS}
    for entry in choices.values():
        assert entry["selected"] == max(STAGES, key=lambda s: ranking(entry["best"][s]))
    selected = {n: choices[n]["selected"] for n in choices}
    assert winner["name"] == max(
        choices, key=lambda n: ranking(choices[n]["best"][selected[n]])
    )
    assert winner["stage"] == selected[winner["name"]]
    loaded = {n: {s: restore(root, n, s, classes) for s in STAGES} for n in WEIGHTS}
    for n, stages in loaded.items():
        # A shared frozen prefix allows both checkpoints to use the same maps.
        for key, value in stages["linear"].prefix.state_dict().items():
            assert torch.equal(value, stages["tune"].prefix.state_dict()[key])
    chosen = {n: loaded[n][s] for n, s in selected.items()}
    for part in ("val", "test"):
        rows = parts[part]
        y = labels(rows, classes)
        rgb = np.load(cache_file(args.cache, part, rows), mmap_mode="r")
        scores, logits = {}, {}
        for name, models in loaded.items():
            buffers = {s: [] for s in STAGES}
            for k in range(0, len(rgb), 24):
                x = input_tensor(np.array(rgb[k : k + 24], copy=True))
                maps = models["linear"].prefix(x)
                for stage, model in models.items():
                    buffers[stage].append(model.classify(model.feature(maps)))
            scores[name] = {}
            for stage in STAGES:
                z = torch.cat(buffers[stage])
                m = details(y, z, classes)
                if part == "val":
                    ref = choices[name]["best"][stage]
                    assert m["correct"] == ref["correct"]
                    assert abs(m["macro_f1"] - ref["macro_f1"]) < 1e-6
                scores[name][stage] = m
                logits[name + "_" + stage] = z.numpy()
                print(
                    part, name, stage, m["correct"], round(m["macro_f1"], 4), flush=True
                )
        save(result / (part + "_metrics.json"), scores)
        np.savez_compressed(
            result / (part + "_logits.npz"),
            **logits,
            truth=y.numpy(),
            ids=np.array([r["photo_id"] for r in rows]),
        )
        with (result / (part + "_predictions.csv")).open(
            "w", encoding="utf-8-sig", newline=""
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(["photo_id", "group", "actual", *logits])
            for i, row in enumerate(rows):
                writer.writerow(
                    [
                        row["photo_id"],
                        row["group"],
                        row["series"],
                        *[classes[int(z[i].argmax())] for z in logits.values()],
                    ]
                )
        if part == "test":
            preds = {n: logits[n + "_" + s].argmax(1) for n, s in selected.items()}
            save(result / "bootstrap.json", bootstrap(rows, y.numpy(), preds))
            bench = latency(chosen, rgb)
    info = dict(
        threads=args.threads,
        torch=torch.__version__,
        torchvision=torchvision.__version__,
        processor=platform.processor(),
        platform=platform.platform(),
        samples=120,
        warmup=12,
        batch=1,
        dtype="float32",
        mode="inference",
    )
    save(result / "latency.json", dict(environment=info, measurements=bench))
    output = {}
    for n, s in selected.items():
        m = scores[n][s]
        output[n] = dict(
            stage=s,
            params=choices[n]["parameters"],
            model_bytes=(root / n / (s + ".pt")).stat().st_size,
            val_macro_f1=choices[n]["best"][s]["macro_f1"],
            **{k: m[k] for k in ("n", "correct", "accuracy", "macro_f1", "top3")},
            median_ms=bench[n]["median_ms"],
            p95_ms=bench[n]["p95_ms"],
        )
    save(result / "summary.json", output)
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    from prepare import VARIANT
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument("--runs", type=Path, default=ROOT / ("runs_" + VARIANT))
    main(parser.parse_args())
