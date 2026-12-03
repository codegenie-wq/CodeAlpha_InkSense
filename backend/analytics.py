import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from ml.models.cnn import InkSenseCNN

from .images import encode

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
EXPERIMENTS = {
    "mnist_v1": ("MNIST CNN V1", "Independent test", "test_metrics.json", "confusion_matrix.npy",
                 "classification_report.csv", {"misclassified": "misclassified_samples.png"}),
    "emnist_v2": ("EMNIST CNN V2", "Validation", "validation_metrics.json",
                  "validation_confusion_matrix.npy", "validation_class_report.csv",
                  {"misclassified": "validation_misclassified.png", "reliability": "validation_reliability.png"}),
    "emnist_v3": ("EMNIST CNN V3", "Independent test", "test_metrics.json",
                  "test_confusion_matrix.npy", "test_classification_report.csv", {}),
}
DATASETS = {
    "mnist": {"name": "MNIST", "classes": 10, "training": 54000,
              "validation": 6000, "test": 10000},
    "emnist": {"name": "EMNIST ByClass", "classes": 62, "training": 628138,
               "validation": 69794, "test": 116323},
}
CLASSES = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else None


def read_csv(path):
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as source:
            return list(csv.DictReader(source))
    return []


def artifact(model, name):
    filename = EXPERIMENTS[model][5].get(name)
    folder = ARTIFACTS / model
    return folder / filename if filename and (folder / filename).is_file() else None


@lru_cache(maxsize=3)
def experiment(model):
    name, split, metrics, matrix, report, images = EXPERIMENTS[model]
    folder = ARTIFACTS / model
    classes = CLASSES[:10] if model == "mnist_v1" else CLASSES
    architecture = InkSenseCNN(len(classes))
    confusion = np.load(folder / matrix, allow_pickle=False) if (folder / matrix).is_file() else None
    pairs = []
    if confusion is not None:
        pairs = sorted(
            ({"actual": classes[i], "predicted": classes[j], "count": int(count)}
             for (i, j), count in np.ndenumerate(confusion) if i != j and count > 0),
            key=lambda pair: pair["count"], reverse=True,
        )[:12]
    history = read_json(folder / "history.json") or {}
    epochs = history.get("history")
    if epochs is None:
        keys = ("train_accuracy", "val_accuracy", "train_loss", "val_loss", "val_macro_f1")
        epochs = [{"epoch": i + 1, **{key: history[key][i] for key in keys
                                      if i < len(history.get(key, []))}}
                  for i in range(len(history.get("train_accuracy", [])))]
    if not epochs:
        epochs = read_json(folder / "epoch_history.json") or []
    rows = read_csv(folder / report)
    return {
        "id": model, "name": name, "split": split, "classes": classes,
        "parameters": sum(parameter.numel() for parameter in architecture.parameters()),
        "architecture": ["28 × 28 grayscale", "Conv 32 · BN · ReLU · Pool",
                         "Conv 64 · BN · ReLU · Pool", "Linear 128 · ReLU · Dropout 0.3",
                         f"Linear {len(classes)}"],
        "metrics": read_json(folder / metrics), "epochs": epochs,
        "configuration": {key: value for key, value in history.items() if key not in {
            "history", "train_accuracy", "val_accuracy", "train_loss", "val_loss", "val_macro_f1"}},
        "confusion": confusion.tolist() if confusion is not None else None,
        "confused_pairs": pairs,
        "class_report": [{"character": row.get("character", row.get("")),
                          "precision": float(row["precision"]), "recall": float(row["recall"]),
                          "f1": float(row.get("f1_score", row.get("f1-score"))),
                          "support": int(float(row["support"]))}
                         for row in rows if row.get("character", row.get("")) in classes],
        "calibration": [{key: float(value) for key, value in row.items()}
                        for row in read_csv(folder / "validation_calibration.csv")],
        "images": {key: f"/api/analytics/{model}/images/{key}" for key in images if artifact(model, key)},
    }


@lru_cache(maxsize=1)
def v5_experiment():
    folder = ARTIFACTS / "emnist_v5"
    benchmark = read_json(folder / "report.json")
    training = read_json(folder / "training.json")
    if not benchmark or not training:
        return None
    release = benchmark["release"]
    measured = benchmark.get("official_independent_v5") or benchmark["audit"]["native"]["v5"]
    overall = {key: measured[key] for key in ("samples", "accuracy", "macro_f1", "top3", "top5", "ece",
                                               "median_ms", "p95_ms")}
    overall.update({f"{key}_accuracy": value for key, value in measured["category_accuracy"].items()})
    original = experiment("emnist_v3")
    config = {key: value for key, value in training["config"].items() if key != "development_manifest"}
    config.update({"duration_seconds": training["training_seconds"], "production_pipeline": release["production"],
                   "view_variant": release["variant"], "specialist_deployed": release["fusion"],
                   "temperatures": release["temperatures"]})
    comparisons = []
    for key in ("native", "shifted", "clean_holdout", "scan_holdout", "browser_synthetic",
                "human_heldout", "previously_reported"):
        cohort = benchmark["audit"][key]
        comparisons.append({"id": key, "samples": cohort["v5"]["samples"],
                            "v4": cohort["v4"].get("accuracy"), "v5": cohort["v5"].get("accuracy")})
    training_rows = [{"epoch": row["epoch"], "train_loss": row["loss"],
                      "val_accuracy": row["metrics"]["native"]["accuracy"] * 100,
                      "val_macro_f1": row["metrics"]["native"]["macro_f1"]}
                     for row in training["history"]]
    return {"id": "emnist_v5", "name": "EMNIST CNN V5",
            "split": "Independent test" if "official_independent_v5" in benchmark else "Validation audit",
            "classes": CLASSES, "parameters": original["parameters"], "architecture": original["architecture"],
            "metrics": overall, "epochs": training_rows, "configuration": config, "confusion": None,
            "confused_pairs": [], "class_report": [{"character": label, **values}
                                                  for label, values in measured["per_class"].items()],
            "calibration": [{"mean_confidence": point["confidence"], "accuracy": point["accuracy"],
                             "samples": point["samples"]} for point in measured["calibration"]],
            "images": {}, "application_comparison": comparisons}


@lru_cache(maxsize=2)
def dataset(name):
    # Read labels and seek to one example per class. Full image files stay on disk.
    spec = DATASETS[name]
    emnist = name == "emnist"
    raw = ROOT / "data" / ("EMNIST" if emnist else "MNIST") / "raw"
    prefix = "emnist-byclass-" if emnist else ""
    samples = {}
    distribution = [
        {key: value if key == "character" else int(value) for key, value in row.items()}
        for row in read_csv(ARTIFACTS / "datasets/emnist_distribution.csv")
    ] if emnist else []
    training_labels = raw / f"{prefix}train-labels-idx1-ubyte"
    test_labels = raw / f"{prefix}{'test' if emnist else 't10k'}-labels-idx1-ubyte"
    images = raw / f"{prefix}train-images-idx3-ubyte"
    labels = training_labels.read_bytes()[8:] if training_labels.is_file() else b""
    if labels and not distribution and test_labels.is_file():
        test = test_labels.read_bytes()[8:]
        distribution = [{"character": str(i), "train_samples": labels.count(i),
                         "test_samples": test.count(i)} for i in range(10)]
    if labels and images.is_file():
        with images.open("rb") as source:
            for index, symbol in enumerate(CLASSES[:spec["classes"]]):
                position = labels.find(bytes([index]))
                if position < 0:
                    continue
                source.seek(16 + position * 784)
                pixels = source.read(784)
                if len(pixels) == 784:
                    example = Image.frombytes("L", (28, 28), pixels)
                    if emnist:
                        example = example.transpose(Image.Transpose.TRANSPOSE)
                    samples[symbol] = encode(example)
    return {**spec, "characters": CLASSES[:spec["classes"]], "samples": samples,
            "distribution": distribution}

