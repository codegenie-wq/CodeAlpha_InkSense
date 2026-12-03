import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from collections import Counter
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts" / "datasets"

ARTIFACTS.mkdir(parents=True, exist_ok=True)

torch.manual_seed(42)

print("=" * 60)
print("INKSENSE - EMNIST BYCLASS EXPLORATION")
print("=" * 60)


def correct_orientation(image):
    return image.transpose(-2, -1)


transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Lambda(correct_orientation)
])

print("\nLoading training dataset...")

train = datasets.EMNIST(
    root=DATA,
    split="byclass",
    train=True,
    download=True,
    transform=transform
)

print("\nLoading testing dataset...")

test = datasets.EMNIST(
    root=DATA,
    split="byclass",
    train=False,
    download=True,
    transform=transform
)

classes = train.classes

print("\nDATASET SUMMARY")
print("Training samples:", len(train))
print("Testing samples:", len(test))
print("Total samples:", len(train) + len(test))
print("Number of classes:", len(classes))
print("Image shape:", train[0][0].shape)
print("Classes:", classes)

train_counts = Counter(train.targets.tolist())
test_counts = Counter(test.targets.tolist())

rows = []

print("\nCLASS DISTRIBUTION")

for i, char in enumerate(classes):
    print(
        f"{i:2d} | {char} | "
        f"Train: {train_counts[i]:6d} | "
        f"Test: {test_counts[i]:6d}"
    )

    rows.append({
        "class_id": i,
        "character": char,
        "train_samples": train_counts[i],
        "test_samples": test_counts[i]
    })

df = pd.DataFrame(rows)

df.to_csv(
    ARTIFACTS / "emnist_distribution.csv",
    index=False
)

print("\nCLASS IMBALANCE")
print("Largest class:", df["train_samples"].max())
print("Smallest class:", df["train_samples"].min())

ratio = (
    df["train_samples"].max()
    / df["train_samples"].min()
)

print(f"Imbalance ratio: {ratio:.2f}:1")

# Class distribution chart

plt.figure(figsize=(18, 6))

plt.bar(
    df["character"],
    df["train_samples"],
    color="#648B79"
)

plt.title("InkSense - EMNIST Class Distribution")
plt.xlabel("Character")
plt.ylabel("Training samples")
plt.tight_layout()

plt.savefig(
    ARTIFACTS / "emnist_distribution.png",
    dpi=150
)

# Display one random example from each class

fig, axes = plt.subplots(
    7, 9,
    figsize=(15, 12)
)

for ax in axes.flat:
    ax.axis("off")

for i, char in enumerate(classes):
    indices = torch.where(train.targets == i)[0]

    random_index = torch.randint(
        len(indices), (1,)
    ).item()

    index = indices[random_index].item()

    image, label = train[index]

    axes.flat[i].imshow(
        image.squeeze(),
        cmap="gray"
    )

    axes.flat[i].set_title(
        f"{char} [{label}]"
    )

plt.suptitle(
    "InkSense - All 62 Handwritten Classes",
    fontsize=18
)

plt.tight_layout()

plt.savefig(
    ARTIFACTS / "emnist_samples.png",
    dpi=150
)

print("\nArtifacts saved to:", ARTIFACTS)
print("EMNIST exploration completed successfully.")

plt.show()