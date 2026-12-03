import json
import time
from pathlib import Path

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

from ml.models.cnn import InkSenseCNN


ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts" / "mnist_v1"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 256

print("=" * 60)
print("INKSENSE CNN V1 - TEST EVALUATION")
print("=" * 60)

print("Device:", DEVICE)

# Load trained model

model = InkSenseCNN(num_classes=10).to(DEVICE)

model.load_state_dict(
    torch.load(
        ARTIFACTS / "best_model.pth",
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()

# Load untouched test dataset

test_data = datasets.MNIST(
    root=DATA,
    train=False,
    download=True,
    transform=transforms.ToTensor()
)

test_loader = DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Test samples:", len(test_data))

# Store predictions

all_labels = []
all_predictions = []
all_confidences = []

wrong_samples = []

top3_correct = 0
total = 0

start = time.perf_counter()

with torch.inference_mode():

    for images, labels in test_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidence, predictions = (
            probabilities.max(dim=1)
        )

        top3 = probabilities.topk(
            3, dim=1
        ).indices

        top3_correct += (
            top3 == labels.unsqueeze(1)
        ).any(dim=1).sum().item()

        total += labels.size(0)

        all_labels.extend(
            labels.cpu().tolist()
        )

        all_predictions.extend(
            predictions.cpu().tolist()
        )

        all_confidences.extend(
            confidence.cpu().tolist()
        )

        wrong_indices = (
            predictions != labels
        ).nonzero(as_tuple=True)[0]

        for i in wrong_indices.tolist():

            wrong_samples.append({
                "image": images[i].cpu(),
                "actual": labels[i].item(),
                "predicted": predictions[i].item(),
                "confidence": confidence[i].item()
            })

if DEVICE.type == "cuda":
    torch.cuda.synchronize()

elapsed = time.perf_counter() - start

# Calculate evaluation metrics

accuracy = accuracy_score(
    all_labels, all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

metrics = {
    "test_samples": total,
    "correct_predictions": total - len(wrong_samples),
    "incorrect_predictions": len(wrong_samples),
    "accuracy": accuracy,
    "macro_precision": precision,
    "macro_recall": recall,
    "macro_f1": f1,
    "top3_accuracy": top3_correct / total,
    "mean_confidence": float(
        np.mean(all_confidences)
    ),
    "evaluation_seconds": elapsed,
    "average_evaluation_ms_per_image": (
        elapsed / total * 1000
    ),
    "model_size_mb": (
        (ARTIFACTS / "best_model.pth").stat().st_size
        / (1024 ** 2)
    ),
    "device": str(DEVICE)
}

# Single-image inference latency

sample = test_data[0][0].unsqueeze(0).to(DEVICE)

with torch.inference_mode():

    for _ in range(20):
        model(sample)

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    times = []

    for _ in range(100):

        t = time.perf_counter()

        model(sample)

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

        times.append(
            (time.perf_counter() - t) * 1000
        )

metrics["single_image_latency_ms"] = float(
    np.mean(times)
)

metrics["p95_latency_ms"] = float(
    np.percentile(times, 95)
)

# Display results

print("\nFINAL TEST RESULTS")

print(f"Accuracy:       {accuracy * 100:.2f}%")
print(f"Macro Precision: {precision:.4f}")
print(f"Macro Recall:    {recall:.4f}")
print(f"Macro F1:        {f1:.4f}")

print(
    f"Top-3 Accuracy: "
    f"{metrics['top3_accuracy'] * 100:.2f}%"
)

print(
    f"Mean Confidence: "
    f"{metrics['mean_confidence'] * 100:.2f}%"
)

print(
    f"Correct Predictions: "
    f"{metrics['correct_predictions']}"
)

print(
    f"Wrong Predictions: "
    f"{metrics['incorrect_predictions']}"
)

print(
    f"Single Image Latency: "
    f"{metrics['single_image_latency_ms']:.2f} ms"
)

print(
    f"P95 Latency: "
    f"{metrics['p95_latency_ms']:.2f} ms"
)

print(
    f"Model Size: "
    f"{metrics['model_size_mb']:.2f} MB"
)

# Save metrics

with open(
    ARTIFACTS / "test_metrics.json",
    "w"
) as file:

    json.dump(metrics, file, indent=4)

# Classification report

report = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(10)),
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    ARTIFACTS / "classification_report.csv"
)

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        all_labels,
        all_predictions,
        digits=4,
        zero_division=0
    )
)

# Confusion matrix

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(10))
)

np.save(
    ARTIFACTS / "confusion_matrix.npy",
    cm
)

fig, ax = plt.subplots(figsize=(9, 8))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=list(range(10))
)

display.plot(
    cmap="Greens",
    ax=ax,
    values_format="d",
    colorbar=False
)

ax.set_title(
    "InkSense CNN V1 - Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    ARTIFACTS / "confusion_matrix.png",
    dpi=150
)

# Inspect most confident mistakes

wrong_samples.sort(
    key=lambda x: x["confidence"],
    reverse=True
)

if wrong_samples:

    fig, axes = plt.subplots(
        4, 5,
        figsize=(14, 11)
    )

    for ax in axes.flat:
        ax.axis("off")

    for i, sample in enumerate(
        wrong_samples[:20]
    ):

        ax = axes.flat[i]

        ax.imshow(
            sample["image"].squeeze(),
            cmap="gray"
        )

        ax.set_title(
            f"Actual: {sample['actual']}"
            f" | Pred: {sample['predicted']}\n"
            f"Confidence: "
            f"{sample['confidence'] * 100:.1f}%",
            color="darkred",
            fontsize=10
        )

    fig.suptitle(
        "InkSense - Most Confident Incorrect Predictions",
        fontsize=16
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    plt.savefig(
        ARTIFACTS / "misclassified_samples.png",
        dpi=150
    )

print("\nEVALUATION COMPLETE")
print("Artifacts saved to:", ARTIFACTS)

plt.show()