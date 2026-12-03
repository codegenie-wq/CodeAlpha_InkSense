"""Train a bounded, resumable CPU candidate without touching the official test split."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score

from ml.models.cnn import InkSenseCNN
from ml.recognition.engine import RecognitionEngine
from ml.recognition.v5 import CLASSES, augment_batch

ROOT = Path(__file__).resolve().parents[2]
SEED = 5125


def pool(data, train=True):
    split = "train" if train else "test"
    root = data / "EMNIST/raw"
    stem = f"emnist-byclass-{split}"
    labels = np.memmap(root / f"{stem}-labels-idx1-ubyte", mode="r", dtype=np.uint8, offset=8)
    images = np.memmap(root / f"{stem}-images-idx3-ubyte", mode="r", dtype=np.uint8,
                       offset=16, shape=(len(labels), 28, 28))
    return images, labels


def to_tensor(images, ids):
    # EMNIST IDX is transposed once, matching the original training transform.
    return torch.from_numpy(np.array(images[ids].transpose(0, 2, 1), copy=True))[:, None].float().div_(255)


def stratified(indices, labels, per_class, rng):
    return np.concatenate([rng.choice(indices[labels[indices] == label], per_class, replace=False)
                           for label in range(62)])


def validation_ids(labels):
    with np.load(ROOT / "artifacts/emnist_v2/split_indices.npz") as partition:
        ids = stratified(partition["val_indices"], labels, 140, np.random.default_rng(SEED + 1))
    grouped = ids.reshape(62, 140)
    return tuple(x.ravel() for x in (grouped[:, :50], grouped[:, 50:100], grouped[:, 100:]))


def application_samples(samples, split, engine):
    tensors, labels, names = [], [], []
    for index, symbol in enumerate(CLASSES):
        folder = samples / split / f"u{ord(symbol):04x}"
        for path in sorted(folder.glob("*.png")):
            with Image.open(path) as img:
                result = engine.predict(img, profile="v4_production")
            tensors.append(result["preprocessing"]["tensor"][0])
            labels.append(index)
            names.append(path)
    return torch.stack(tensors) if tensors else torch.empty(0, 1, 28, 28), np.array(labels, dtype=np.int64), names


def basic_scores(model, pixels, labels):
    if not len(labels):
        return None
    with torch.inference_mode():
        predicted = np.concatenate([model(batch).argmax(1).numpy() for batch in pixels.split(256)])
    return {"accuracy": float(accuracy_score(labels, predicted)),
            "macro_f1": float(f1_score(labels, predicted, labels=np.unique(labels), average="macro", zero_division=0))}


def score(model, cohorts):
    model.eval()
    metrics = {key: basic_scores(model, x, y) for key, (x, y) in cohorts.items()}
    value = .48 * metrics["native"]["macro_f1"] + .52 * metrics["shifted"]["macro_f1"]
    if metrics["development"]:
        value = .97 * value + .03 * metrics["development"]["accuracy"]
    return value, metrics


def atomic_save(value, path):
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    temp.replace(path)


def training_ids(train_indices, labels, sample_count, rng):
    groups = [train_indices[labels[train_indices] == label] for label in range(62)]
    counts = np.array([len(group) for group in groups])
    weights = np.sqrt(counts / counts.sum())
    quotas = np.minimum(counts, np.rint(sample_count * weights / weights.sum()).astype(int))
    selected = np.concatenate([rng.choice(group, quota, replace=False) for group, quota in zip(groups, quotas)])
    return rng.permutation(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--samples", type=Path, default=ROOT / "runtime/studio-samples")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--images-per-epoch", type=int, default=24000)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    output = args.output.resolve()
    if ROOT / "artifacts" in (output, *output.parents):
        parser.error("Train into a new directory outside the original experiment assets.")
    if args.epochs < 1 or args.images_per_epoch < 620 or args.threads < 1:
        parser.error("Use positive settings with at least 620 images per epoch.")
    args.output.mkdir(parents=True, exist_ok=True)
    latest = args.output / "resume.pth"
    if not latest.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty output directory or an existing V5 checkpoint directory.")

    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, args.threads))
    cv2.setNumThreads(1)
    images, labels = pool(args.data)
    with np.load(ROOT / "artifacts/emnist_v2/split_indices.npz") as split:
        train_ids = split["train_indices"]
    count = np.bincount(labels[train_ids], minlength=62)
    loss_weights = torch.from_numpy((count / count.mean()) ** -.25).float()
    loss_weights /= loss_weights.mean()
    selection_ids, _, _ = validation_ids(labels)
    native = to_tensor(images, selection_ids)
    shifted = augment_batch(native, torch.Generator().manual_seed(SEED + 2), amount=1)
    engine = RecognitionEngine()
    development, dev_labels, names = application_samples(args.samples, "development", engine)
    cohorts = {"native": (native, labels[selection_ids]), "shifted": (shifted, labels[selection_ids]),
               "development": (development, dev_labels)}
    teacher = engine.models["characters"]
    model = InkSenseCNN(62)
    model.load_state_dict(teacher.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00018, weight_decay=.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=.00004)
    config = {"seed": SEED, "epochs": args.epochs, "images_per_epoch": args.images_per_epoch,
              "batch_size": 128, "initial_lr": .00018, "threads": torch.get_num_threads(),
              "patience": 1, "transformed_fraction": .72, "native_teacher_weight": .18,
              "development_samples": len(dev_labels), "development_manifest": [
                  (path.parent.name + "/" + path.name, hashlib.sha256(path.read_bytes()).hexdigest()) for path in names]}
    start_epoch, best_score, stalled, elapsed, history = 0, -1., 0, 0., []
    baseline_score, baseline = score(teacher, cohorts)
    if latest.exists():
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if saved["config"] != config:
            parser.error("Resume requires the same arguments and development set.")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        start_epoch, best_score, stalled, elapsed, history = (saved[key] for key in
            ("epoch", "best_score", "stalled", "elapsed", "history"))
        print(f"Resuming after epoch {start_epoch}.", flush=True)
    print(f"Baseline selection score {baseline_score:.4f}: {baseline}", flush=True)
    start = time.perf_counter()
    for index in range(start_epoch, args.epochs):
        if stalled >= config["patience"]:
            break
        torch.manual_seed(SEED + index * 11)
        augment_rng = torch.Generator().manual_seed(SEED + index * 11 + 1)
        ids = training_ids(train_ids, labels, args.images_per_epoch, np.random.default_rng(SEED + index * 11 + 2))
        model.train()
        running = 0.
        for first in range(0, len(ids), config["batch_size"]):
            batch = ids[first:first + config["batch_size"]]
            x = to_tensor(images, batch)
            y = torch.from_numpy(labels[batch].astype(np.int64))
            a = augment_batch(x, augment_rng)
            unchanged = (a == x).flatten(1).all(1)
            logits = model(a)
            loss = F.cross_entropy(logits, y, weight=loss_weights)
            if unchanged.any():
                with torch.no_grad():
                    targets = (teacher(x[unchanged]) / 2).softmax(1)
                loss += .18 * 4 * F.kl_div((logits[unchanged] / 2).log_softmax(1), targets, reduction="batchmean")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(batch)
        value, metrics = score(model, cohorts)
        improved = value > best_score + .0004
        if improved:
            best_score = value
            stalled = 0
            atomic_save(model.state_dict(), args.output / "candidate.pth")
        else:
            stalled += 1
        history.append({"epoch": index + 1, "images": len(ids), "loss": running / len(ids),
                        "selection_score": value, "selected": improved, "metrics": metrics,
                        "lr": optimizer.param_groups[0]["lr"], "elapsed_seconds": elapsed + time.perf_counter() - start})
        scheduler.step()
        atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                     "config": config, "epoch": index + 1, "best_score": best_score, "stalled": stalled,
                     "elapsed": history[-1]["elapsed_seconds"], "history": history}, latest)
        print(json.dumps(history[-1]), flush=True)
    result = {"config": config, "baseline": baseline, "baseline_selection_score": baseline_score,
              "history": history, "training_seconds": history[-1]["elapsed_seconds"]}
    (args.output / "training.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

