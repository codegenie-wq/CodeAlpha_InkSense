
import json
import time
from pathlib import Path

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from ml.models.cnn import InkSenseCNN
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts" / "emnist_v2"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("INKSENSE CNN V2 - VALIDATION DIAGNOSTICS")
print("=" * 60)

print("Device:", DEVICE)


# Image orientation correction

def correct_orientation(image):
    return image.transpose(-2, -1)


transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Lambda(correct_orientation)
])


# Load original validation split

dataset = datasets.EMNIST(
    root=DATA,
    split="byclass",
    train=True,
    download=False,
    transform=transform
)

split = np.load(
    ARTIFACTS / "split_indices.npz"
)

val_indices = split["val_indices"]

val_data = Subset(dataset, val_indices)

loader = DataLoader(
    val_data,
    batch_size=256,
    shuffle=False,
    num_workers=0
)

classes = dataset.classes

NUM_CLASSES = len(classes)

print("Validation samples:", len(val_data))


# Load best trained model

model = InkSenseCNN(
    num_classes=NUM_CLASSES
).to(DEVICE)

model.load_state_dict(
    torch.load(
        ARTIFACTS / "best_model.pth",
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()


# Prediction storage

all_labels = []
all_predictions = []
all_confidences = []

wrong_samples = []

top3_correct = 0
top5_correct = 0

total = 0

start = time.perf_counter()


with torch.inference_mode():

    for images, labels in tqdm(
        loader,
        desc="Analyzing validation set"
    ):

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        logits = model(images)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        confidence, predictions = (
            probabilities.max(dim=1)
        )

        top5 = probabilities.topk(
            5, dim=1
        ).indices

        top3_correct += (
            top5[:, :3] == labels.unsqueeze(1)
        ).any(dim=1).sum().item()

        top5_correct += (
            top5 == labels.unsqueeze(1)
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

        # Keep the most confident errors from each batch

        wrong = (
            predictions != labels
        ).nonzero(as_tuple=True)[0]

        if len(wrong) > 0:

            ranked = wrong[
                confidence[wrong].argsort(
                    descending=True
                )[:20]
            ]

            for i in ranked.tolist():

                wrong_samples.append({
                    "image": images[i].cpu().clone(),
                    "actual": classes[labels[i].item()],
                    "predicted": classes[
                        predictions[i].item()
                    ],
                    "confidence": confidence[i].item()
                })

            wrong_samples.sort(
                key=lambda x: x["confidence"],
                reverse=True
            )

            wrong_samples = wrong_samples[:30]


if DEVICE.type == "cuda":
    torch.cuda.synchronize()

elapsed = time.perf_counter() - start

y_true = np.array(all_labels)
y_pred = np.array(all_predictions)
conf = np.array(all_confidences)

correct = y_true == y_pred


# Overall metrics

accuracy = accuracy_score(y_true, y_pred)

macro_f1 = f1_score(
    y_true,
    y_pred,
    labels=list(range(NUM_CLASSES)),
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)


# Category-wise recognition accuracy

groups = {
    "digits": (y_true >= 0) & (y_true < 10),
    "uppercase": (y_true >= 10) & (y_true < 36),
    "lowercase": (y_true >= 36) & (y_true < 62)
}

group_metrics = {}

print("\nCATEGORY-WISE ACCURACY")

for name, mask in groups.items():

    group_accuracy = float(
        correct[mask].mean()
    )

    group_metrics[name] = {
        "accuracy": group_accuracy,
        "samples": int(mask.sum())
    }

    print(
        f"{name.capitalize():12s}: "
        f"{group_accuracy * 100:.2f}%"
    )


# Per-class classification report

report = classification_report(
    y_true,
    y_pred,
    labels=list(range(NUM_CLASSES)),
    target_names=classes,
    output_dict=True,
    zero_division=0
)

rows = []

for i, char in enumerate(classes):

    rows.append({
        "class_id": i,
        "character": char,
        "precision": report[char]["precision"],
        "recall": report[char]["recall"],
        "f1_score": report[char]["f1-score"],
        "support": report[char]["support"]
    })

df = pd.DataFrame(rows)

df.to_csv(
    ARTIFACTS / "validation_class_report.csv",
    index=False
)

weakest = df.sort_values(
    "f1_score"
).head(15)

strongest = df.sort_values(
    "f1_score",
    ascending=False
).head(10)

print("\n15 WEAKEST CHARACTERS")

print(
    weakest[
        ["character", "precision", "recall",
         "f1_score", "support"]
    ].to_string(index=False)
)

print("\n10 STRONGEST CHARACTERS")

print(
    strongest[
        ["character", "f1_score"]
    ].to_string(index=False)
)


# Confusion matrix

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(NUM_CLASSES))
)

np.save(
    ARTIFACTS / "validation_confusion_matrix.npy",
    cm
)

confusions = []

for actual in range(NUM_CLASSES):

    for predicted in range(NUM_CLASSES):

        if actual != predicted:

            count = int(cm[actual, predicted])

            if count > 0:

                confusions.append({
                    "actual": classes[actual],
                    "predicted": classes[predicted],
                    "count": count,
                    "error_rate": (
                        count / cm[actual].sum()
                    )
                })

confusion_df = pd.DataFrame(confusions)

confusion_df = confusion_df.sort_values(
    "count",
    ascending=False
)

confusion_df.to_csv(
    ARTIFACTS / "confused_pairs.csv",
    index=False
)

print("\n20 MOST FREQUENT CONFUSIONS")

print(
    confusion_df.head(20).to_string(
        index=False
    )
)


# Expected Calibration Error

bins = np.linspace(0, 1, 16)

calibration_rows = []

ece = 0.0

for low, high in zip(
    bins[:-1], bins[1:]
):

    mask = (conf > low) & (conf <= high)

    count = int(mask.sum())

    if count == 0:
        continue

    bin_accuracy = float(
        correct[mask].mean()
    )

    bin_confidence = float(
        conf[mask].mean()
    )

    gap = abs(
        bin_accuracy - bin_confidence
    )

    ece += (count / total) * gap

    calibration_rows.append({
        "mean_confidence": bin_confidence,
        "accuracy": bin_accuracy,
        "samples": count
    })

calibration_df = pd.DataFrame(
    calibration_rows
)

calibration_df.to_csv(
    ARTIFACTS / "validation_calibration.csv",
    index=False
)


# Save diagnostic metrics

metrics = {
    "evaluation_split": "validation",
    "samples": total,
    "accuracy": float(accuracy),
    "macro_f1": float(macro_f1),
    "weighted_f1": float(weighted_f1),
    "top3_accuracy": top3_correct / total,
    "top5_accuracy": top5_correct / total,
    "mean_confidence": float(conf.mean()),
    "expected_calibration_error": float(ece),
    "correct_predictions": int(correct.sum()),
    "incorrect_predictions": int((~correct).sum()),
    "category_metrics": group_metrics,
    "evaluation_seconds": elapsed
}

with open(
    ARTIFACTS / "validation_metrics.json",
    "w"
) as file:

    json.dump(metrics, file, indent=4)

print("\n" + "=" * 60)
print("VALIDATION SUMMARY")
print("=" * 60)

print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Macro F1: {macro_f1:.4f}")
print(f"Weighted F1: {weighted_f1:.4f}")

print(
    f"Top-3 Accuracy: "
    f"{top3_correct / total * 100:.2f}%"
)

print(
    f"Top-5 Accuracy: "
    f"{top5_correct / total * 100:.2f}%"
)

print(f"Mean Confidence: {conf.mean() * 100:.2f}%")
print(f"Expected Calibration Error: {ece:.4f}")

print(
    f"Incorrect predictions: "
    f"{int((~correct).sum())}"
)


# Plot 1 - Normalized confusion matrix

normalized_cm = cm / np.maximum(
    cm.sum(axis=1, keepdims=True),
    1
)

fig, ax = plt.subplots(
    figsize=(18, 16)
)

image = ax.imshow(
    normalized_cm,
    cmap="Greens",
    vmin=0,
    vmax=1
)

ax.set_xticks(range(NUM_CLASSES))
ax.set_yticks(range(NUM_CLASSES))

ax.set_xticklabels(
    classes,
    fontsize=8
)

ax.set_yticklabels(
    classes,
    fontsize=8
)

ax.set_xlabel("Predicted Character")
ax.set_ylabel("Actual Character")

ax.set_title(
    "InkSense CNN V2 - Normalized Confusion Matrix"
)

fig.colorbar(image, ax=ax)

fig.tight_layout()

fig.savefig(
    ARTIFACTS / "validation_confusion_matrix.png",
    dpi=160
)

plt.close(fig)


# Plot 2 - Per-class F1 scores

fig, ax = plt.subplots(
    figsize=(18, 6)
)

colors = [
    "#648B79" if v >= 0.8
    else "#B38A50" if v >= 0.6
    else "#B65C5C"
    for v in df["f1_score"]
]

ax.bar(
    df["character"],
    df["f1_score"],
    color=colors
)

ax.axhline(
    macro_f1,
    linestyle="--",
    color="black",
    label=f"Macro F1: {macro_f1:.4f}"
)

ax.set_ylim(0, 1.05)
ax.set_xlabel("Character")
ax.set_ylabel("F1 Score")

ax.set_title(
    "InkSense CNN V2 - Character-wise F1 Scores"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    ARTIFACTS / "validation_class_f1.png",
    dpi=160
)

plt.close(fig)


# Plot 3 - Reliability diagram

fig, ax = plt.subplots(
    figsize=(7, 7)
)

ax.plot(
    [0, 1],
    [0, 1],
    "--",
    color="gray",
    label="Perfect calibration"
)

ax.plot(
    calibration_df["mean_confidence"],
    calibration_df["accuracy"],
    marker="o",
    color="#648B79",
    label="InkSense CNN V2"
)

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)

ax.set_xlabel("Mean Confidence")
ax.set_ylabel("Observed Accuracy")

ax.set_title(
    f"Reliability Diagram - ECE: {ece:.4f}"
)

ax.grid(alpha=0.3)
ax.legend()

fig.tight_layout()

fig.savefig(
    ARTIFACTS / "validation_reliability.png",
    dpi=150
)

plt.close(fig)


# Plot 4 - Confident incorrect predictions

fig, axes = plt.subplots(
    5, 6,
    figsize=(16, 13)
)

for ax in axes.flat:
    ax.axis("off")

for i, sample in enumerate(wrong_samples):

    ax = axes.flat[i]

    ax.imshow(
        sample["image"].squeeze(),
        cmap="gray"
    )

    ax.set_title(
        f"True: {sample['actual']} | "
        f"Pred: {sample['predicted']}\n"
        f"{sample['confidence'] * 100:.1f}%",
        color="darkred",
        fontsize=10
    )

fig.suptitle(
    "InkSense CNN V2 - Most Confident Errors",
    fontsize=17
)

fig.tight_layout(
    rect=[0, 0, 1, 0.95]
)

fig.savefig(
    ARTIFACTS / "validation_misclassified.png",
    dpi=150
)

plt.close(fig)

print("\nDIAGNOSTICS COMPLETE")
print("Artifacts saved to:", ARTIFACTS)
