
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from tqdm import tqdm

from ml.models.cnn import InkSenseCNN


ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts" / "emnist_v2"

ARTIFACTS.mkdir(parents=True, exist_ok=True)

SEED = 42
BATCH_SIZE = 128
EPOCHS = 5
LR = 0.001
NUM_CLASSES = 62

torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("INKSENSE CNN V2 - EMNIST TRAINING")
print("=" * 60)
print("Training device:", device)


# Correct EMNIST image orientation

def correct_orientation(image):
    return image.transpose(-2, -1)


transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Lambda(correct_orientation)
])


# Load the dataset

dataset = datasets.EMNIST(
    root=DATA,
    split="byclass",
    train=True,
    download=True,
    transform=transform
)

classes = dataset.classes
targets = dataset.targets.numpy()

indices = np.arange(len(dataset))


# Stratified training-validation split

train_indices, val_indices = train_test_split(
    indices,
    test_size=0.1,
    random_state=SEED,
    stratify=targets
)

np.savez_compressed(
    ARTIFACTS / "split_indices.npz",
    train_indices=train_indices,
    val_indices=val_indices
)

train_data = Subset(dataset, train_indices)
val_data = Subset(dataset, val_indices)

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# Initialize the model

model = InkSenseCNN(
    num_classes=NUM_CLASSES
).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LR
)


history = {
    "train_loss": [],
    "train_accuracy": [],
    "val_loss": [],
    "val_accuracy": [],
    "val_macro_f1": []
}

best_f1 = -1.0
best_epoch = 0
best_accuracy = 0.0

print("\nDATASET INFORMATION")
print("Training samples:", len(train_data))
print("Validation samples:", len(val_data))
print("Number of classes:", NUM_CLASSES)
print("Batch size:", BATCH_SIZE)
print("Epochs:", EPOCHS)

print(
    "Trainable parameters:",
    sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )
)

start = time.perf_counter()


# Training loop

for epoch in range(EPOCHS):

    epoch_start = time.perf_counter()

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(
        train_loader,
        desc=f"Epoch {epoch + 1}/{EPOCHS}"
    )

    for images, labels in progress:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += (
            loss.item() * labels.size(0)
        )

        predictions = outputs.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

        progress.set_postfix(
            loss=f"{running_loss / total:.4f}",
            acc=f"{100 * correct / total:.2f}%"
        )

    train_loss = running_loss / total
    train_accuracy = 100 * correct / total


    # Validation

    model.eval()

    val_loss = 0.0
    val_total = 0
    val_correct = 0

    all_labels = []
    all_predictions = []

    with torch.inference_mode():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += (
                loss.item() * labels.size(0)
            )

            predictions = outputs.argmax(dim=1)

            val_correct += (
                predictions == labels
            ).sum().item()

            val_total += labels.size(0)

            all_labels.extend(
                labels.cpu().tolist()
            )

            all_predictions.extend(
                predictions.cpu().tolist()
            )

    val_loss /= val_total

    val_accuracy = (
        100 * val_correct / val_total
    )

    val_f1 = f1_score(
        all_labels,
        all_predictions,
        labels=list(range(NUM_CLASSES)),
        average="macro",
        zero_division=0
    )


    # Record metrics

    history["train_loss"].append(train_loss)

    history["train_accuracy"].append(
        train_accuracy
    )

    history["val_loss"].append(val_loss)

    history["val_accuracy"].append(
        val_accuracy
    )

    history["val_macro_f1"].append(
        float(val_f1)
    )

    epoch_time = (
        time.perf_counter() - epoch_start
    )

    print(
        f"\nEpoch {epoch + 1}/{EPOCHS}"
        f"\nTrain Loss: {train_loss:.4f}"
        f"\nTrain Accuracy: {train_accuracy:.2f}%"
        f"\nValidation Loss: {val_loss:.4f}"
        f"\nValidation Accuracy: {val_accuracy:.2f}%"
        f"\nValidation Macro F1: {val_f1:.4f}"
        f"\nEpoch Time: {epoch_time / 60:.2f} minutes"
    )


    # Checkpoint based on Macro F1

    if val_f1 > best_f1:

        best_f1 = float(val_f1)
        best_epoch = epoch + 1
        best_accuracy = val_accuracy

        torch.save(
            model.state_dict(),
            ARTIFACTS / "best_model.pth"
        )

        print("Best model saved!")


    # Save a recovery checkpoint after every epoch

    torch.save(
        {
            "epoch": epoch + 1,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "history": history,
            "best_f1": best_f1,
            "best_epoch": best_epoch,
            "best_accuracy": best_accuracy
        },
        ARTIFACTS / "last_checkpoint.pth"
    )

    with open(
        ARTIFACTS / "history.json",
        "w"
    ) as file:

        json.dump(history, file, indent=4)


# Final experiment summary

elapsed = time.perf_counter() - start

history["best_epoch"] = best_epoch
history["best_val_macro_f1"] = best_f1
history["best_val_accuracy"] = best_accuracy
history["training_seconds"] = elapsed

history["config"] = {
    "dataset": "EMNIST ByClass",
    "seed": SEED,
    "batch_size": BATCH_SIZE,
    "epochs": EPOCHS,
    "learning_rate": LR,
    "num_classes": NUM_CLASSES,
    "device": str(device),
    "checkpoint_metric": "macro_f1",
    "class_weighting": False,
    "augmentation": False,
    "orientation": "transpose"
}

with open(
    ARTIFACTS / "history.json",
    "w"
) as file:

    json.dump(history, file, indent=4)


# Save class mapping

class_mapping = {
    i: char
    for i, char in enumerate(classes)
}

with open(
    ARTIFACTS / "class_mapping.json",
    "w"
) as file:

    json.dump(class_mapping, file, indent=4)


# Generate training curves

epochs = range(1, EPOCHS + 1)

fig, axes = plt.subplots(
    1, 3,
    figsize=(17, 5)
)

axes[0].plot(
    epochs,
    history["train_accuracy"],
    marker="o",
    label="Training"
)

axes[0].plot(
    epochs,
    history["val_accuracy"],
    marker="o",
    label="Validation"
)

axes[0].set_title("Accuracy")
axes[0].set_ylabel("Accuracy (%)")
axes[0].legend()

axes[1].plot(
    epochs,
    history["train_loss"],
    marker="o",
    label="Training"
)

axes[1].plot(
    epochs,
    history["val_loss"],
    marker="o",
    label="Validation"
)

axes[1].set_title("Cross-Entropy Loss")
axes[1].legend()

axes[2].plot(
    epochs,
    history["val_macro_f1"],
    marker="o",
    color="#648B79"
)

axes[2].set_title("Validation Macro F1")

for ax in axes:

    ax.set_xlabel("Epoch")
    ax.set_xticks(list(epochs))
    ax.grid(alpha=0.3)

fig.suptitle(
    "InkSense CNN V2 - EMNIST Training Performance",
    fontsize=16
)

fig.tight_layout(
    rect=[0, 0, 1, 0.90]
)

fig.savefig(
    ARTIFACTS / "training_curves.png",
    dpi=150
)

plt.close(fig)

print("\n" + "=" * 60)
print("TRAINING COMPLETE")
print("=" * 60)

print("Best epoch:", best_epoch)
print(f"Best validation Macro F1: {best_f1:.4f}")
print(f"Corresponding accuracy: {best_accuracy:.2f}%")
print(f"Training duration: {elapsed / 60:.2f} minutes")
print("Artifacts saved to:", ARTIFACTS)
