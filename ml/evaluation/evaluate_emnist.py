import json
from pathlib import Path

import torch
import numpy as np
import pandas as pd

from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, f1_score,
    classification_report, confusion_matrix
)
from tqdm import tqdm

from ml.models.cnn import InkSenseCNN

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/emnist_v3"

dataset = datasets.EMNIST(
    root=ROOT / "data",
    split="byclass",
    train=False,
    download=False,
    transform=transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.transpose(-2, -1))
    ])
)

loader = DataLoader(dataset, batch_size=256)

model = InkSenseCNN(num_classes=62)

model.load_state_dict(torch.load(
    OUT / "best_model.pth",
    map_location="cpu",
    weights_only=True
))

model.eval()

actual, predicted, confidence = [], [], []
top3 = top5 = 0

with torch.inference_mode():
    for x, y in tqdm(loader, desc="Final evaluation"):
        p = model(x).softmax(dim=1)
        c, pred = p.max(dim=1)
        top = p.topk(5, dim=1).indices

        actual.extend(y.tolist())
        predicted.extend(pred.tolist())
        confidence.extend(c.tolist())

        top3 += (top[:, :3] == y[:, None]).any(1).sum().item()
        top5 += (top == y[:, None]).any(1).sum().item()

a = np.array(actual)
b = np.array(predicted)
c = np.array(confidence)

correct = a == b
ece = 0.0

bins = np.linspace(0, 1, 16)

for lo, hi in zip(bins[:-1], bins[1:]):
    mask = (c > lo) & (c <= hi)

    if mask.any():
        ece += mask.mean() * abs(
            correct[mask].mean() - c[mask].mean()
        )

metrics = {
    "samples": len(a),
    "accuracy": accuracy_score(a, b),
    "macro_f1": f1_score(a, b, average="macro"),
    "weighted_f1": f1_score(a, b, average="weighted"),
    "top3_accuracy": top3 / len(a),
    "top5_accuracy": top5 / len(a),
    "mean_confidence": float(c.mean()),
    "ece": float(ece),
    "digit_accuracy": float(correct[a < 10].mean()),
    "uppercase_accuracy": float(correct[(a >= 10) & (a < 36)].mean()),
    "lowercase_accuracy": float(correct[a >= 36].mean()),
    "correct": int(correct.sum()),
    "incorrect": int((~correct).sum())
}

(OUT / "test_metrics.json").write_text(
    json.dumps(metrics, indent=4)
)

report = classification_report(
    a, b,
    labels=list(range(62)),
    target_names=dataset.classes,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    OUT / "test_classification_report.csv"
)

np.save(
    OUT / "test_confusion_matrix.npy",
    confusion_matrix(a, b, labels=list(range(62)))
)

print("\nFINAL TEST RESULTS")
print(json.dumps(metrics, indent=4))