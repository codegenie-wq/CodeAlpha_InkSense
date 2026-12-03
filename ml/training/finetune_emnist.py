import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import f1_score
from tqdm import tqdm

from ml.models.cnn import InkSenseCNN

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
V2 = ROOT / "artifacts" / "emnist_v2"
V3 = ROOT / "artifacts" / "emnist_v3"

V3.mkdir(parents=True, exist_ok=True)

SEED = 42
EPOCHS = 2
BATCH_SIZE = 128
LR = 0.0003

torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("INKSENSE CNN V3 - CLASS-BALANCED FINE-TUNING")
print("=" * 60)
print("Device:", device)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x.transpose(-2, -1))
])

dataset = datasets.EMNIST(
    root=DATA,
    split="byclass",
    train=True,
    download=False,
    transform=transform
)

split = np.load(V2 / "split_indices.npz")

train_indices = split["train_indices"]
val_indices = split["val_indices"]

train_loader = DataLoader(
    Subset(dataset, train_indices),
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    Subset(dataset, val_indices),
    batch_size=256,
    shuffle=False,
    num_workers=0
)

# Load existing V2 weights

model = InkSenseCNN(num_classes=62).to(device)

model.load_state_dict(
    torch.load(
        V2 / "best_model.pth",
        map_location=device,
        weights_only=True
    )
)

print("V2 weights loaded successfully.")

# Calculate balanced class weights using training data

counts = np.bincount(
    dataset.targets.numpy()[train_indices],
    minlength=62
)

weights = 1.0 / np.sqrt(counts)
weights /= weights.mean()

class_weights = torch.tensor(
    weights,
    dtype=torch.float32,
    device=device
)

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

validation_criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LR
)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=EPOCHS,
    eta_min=0.00005
)

with open(V2 / "history.json") as f:
    baseline = json.load(f)

baseline_f1 = baseline["best_val_macro_f1"]
baseline_acc = baseline["best_val_accuracy"]

best_f1 = -1.0
best_acc = 0.0
best_epoch = 0
history = []

start = time.perf_counter()

for epoch in range(EPOCHS):

    model.train()

    total = 0
    correct = 0

    progress = tqdm(
        train_loader,
        desc=f"Fine-tuning {epoch + 1}/{EPOCHS}"
    )

    for images, labels in progress:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        logits = model(images)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        correct += (
            logits.argmax(1) == labels
        ).sum().item()

        total += labels.size(0)

        progress.set_postfix(
            loss=f"{loss.item():.4f}",
            acc=f"{100 * correct / total:.2f}%"
        )

    # Validation

    model.eval()

    y_true = []
    y_pred = []
    val_loss = 0.0

    with torch.inference_mode():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)

            val_loss += (
                validation_criterion(logits, labels).item()
                * labels.size(0)
            )

            predictions = logits.argmax(1)

            y_true.extend(labels.cpu().tolist())
            y_pred.extend(predictions.cpu().tolist())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    accuracy = float(
        (y_true == y_pred).mean() * 100
    )

    macro_f1 = float(
        f1_score(
            y_true,
            y_pred,
            average="macro",
            labels=list(range(62)),
            zero_division=0
        )
    )

    results = {
        "epoch": epoch + 1,
        "train_accuracy": 100 * correct / total,
        "val_accuracy": accuracy,
        "val_macro_f1": macro_f1,
        "val_loss": val_loss / len(y_true)
    }

    history.append(results)

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
    print(f"Validation Accuracy: {accuracy:.2f}%")
    print(f"Validation Macro F1: {macro_f1:.4f}")

    if macro_f1 > best_f1:

        best_f1 = macro_f1
        best_acc = accuracy
        best_epoch = epoch + 1

        torch.save(
            model.state_dict(),
            V3 / "best_model.pth"
        )

        print("Best V3 model saved!")

    scheduler.step()

    torch.save({
        "epoch": epoch + 1,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "history": history
    }, V3 / "last_checkpoint.pth")

    with open(V3 / "epoch_history.json", "w") as f:
        json.dump(history, f, indent=4)

elapsed = time.perf_counter() - start

summary = {
    "model": "InkSense CNN V3",
    "base_model": "CNN V2",
    "epochs": EPOCHS,
    "learning_rate": LR,
    "class_weighting": "inverse_square_root",
    "best_epoch": best_epoch,
    "best_val_accuracy": best_acc,
    "best_val_macro_f1": best_f1,
    "baseline_accuracy": baseline_acc,
    "baseline_macro_f1": baseline_f1,
    "macro_f1_improvement": best_f1 - baseline_f1,
    "training_seconds": elapsed,
    "history": history
}

with open(V3 / "history.json", "w") as f:
    json.dump(summary, f, indent=4)

with open(V3 / "class_mapping.json", "w") as f:
    json.dump(
        dict(enumerate(dataset.classes)),
        f,
        indent=4
    )

print("\n" + "=" * 60)
print("FINE-TUNING COMPLETE")
print("=" * 60)

print(f"V2 Accuracy: {baseline_acc:.2f}%")
print(f"V3 Accuracy: {best_acc:.2f}%")

print(f"V2 Macro F1: {baseline_f1:.4f}")
print(f"V3 Macro F1: {best_f1:.4f}")

print(f"F1 Improvement: {best_f1 - baseline_f1:+.4f}")
print(f"Training duration: {elapsed / 60:.2f} minutes")

print("Artifacts:", V3)