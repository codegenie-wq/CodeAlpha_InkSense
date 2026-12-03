import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from tqdm import tqdm

import matplotlib.pyplot as plt

from ml.models.cnn import InkSenseCNN


ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts" / "mnist_v1"

ARTIFACTS.mkdir(parents=True, exist_ok=True)

SEED = 42
BATCH_SIZE = 128
EPOCHS = 5
LR = 0.001

torch.manual_seed(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training device:", device)

transform = transforms.ToTensor()

dataset = datasets.MNIST(
    root=DATA,
    train=True,
    download=True,
    transform=transform
)

train_data, val_data = random_split(
    dataset,
    [54000, 6000],
    generator=torch.Generator().manual_seed(SEED)
)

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

model = InkSenseCNN(
    num_classes=10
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
    "val_accuracy": []
}

best_accuracy = -1.0

print("\nINKSENSE CNN V1")
print("Training samples:", len(train_data))
print("Validation samples:", len(val_data))
print("Epochs:", EPOCHS)

start = time.perf_counter()


for epoch in range(EPOCHS):

    model.train()

    running_loss = 0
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

        running_loss += loss.item() * labels.size(0)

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

    val_loss = 0
    val_correct = 0
    val_total = 0

    with torch.inference_mode():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)

            val_correct += (
                predictions == labels
            ).sum().item()

            val_total += labels.size(0)

    val_loss /= val_total

    val_accuracy = 100 * val_correct / val_total

    history["train_loss"].append(train_loss)
    history["train_accuracy"].append(train_accuracy)
    history["val_loss"].append(val_loss)
    history["val_accuracy"].append(val_accuracy)

    print(
        f"\nEpoch {epoch + 1}/{EPOCHS}"
        f" | Train Loss: {train_loss:.4f}"
        f" | Train Acc: {train_accuracy:.2f}%"
        f" | Val Loss: {val_loss:.4f}"
        f" | Val Acc: {val_accuracy:.2f}%"
    )

    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy

        torch.save(
            model.state_dict(),
            ARTIFACTS / "best_model.pth"
        )

        print("Best model saved!")


elapsed = time.perf_counter() - start

history["best_val_accuracy"] = best_accuracy
history["training_seconds"] = elapsed

history["config"] = {
    "seed": SEED,
    "batch_size": BATCH_SIZE,
    "epochs": EPOCHS,
    "learning_rate": LR,
    "device": str(device),
    "num_classes": 10
}

with open(
    ARTIFACTS / "history.json",
    "w"
) as file:

    json.dump(history, file, indent=4)


epochs = range(1, EPOCHS + 1)

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5)
)

axes[0].plot(
    epochs,
    history["train_accuracy"],
    label="Training"
)

axes[0].plot(
    epochs,
    history["val_accuracy"],
    label="Validation"
)

axes[0].set_title("Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy (%)")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(
    epochs,
    history["train_loss"],
    label="Training"
)

axes[1].plot(
    epochs,
    history["val_loss"],
    label="Validation"
)

axes[1].set_title("Loss")
axes[1].set_xlabel("Epoch")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.suptitle("InkSense CNN V1 - Training Performance")

plt.tight_layout()

plt.savefig(
    ARTIFACTS / "training_curves.png",
    dpi=150
)

plt.close()

print("\nTRAINING COMPLETE")
print(f"Best validation accuracy: {best_accuracy:.2f}%")
print(f"Training duration: {elapsed / 60:.2f} minutes")
print("Artifacts saved to:", ARTIFACTS)