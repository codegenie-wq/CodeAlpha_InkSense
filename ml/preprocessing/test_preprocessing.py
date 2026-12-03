from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

from ml.preprocessing.character import CharacterPreprocessor


ROOT = Path(__file__).resolve().parents[2]

OUTPUT = ROOT / "artifacts" / "preprocessing"
OUTPUT.mkdir(parents=True, exist_ok=True)

# Generate a synthetic test character
image = np.full(
    (280, 280, 3),
    255,
    dtype=np.uint8
)

cv2.putText(
    image,
    "A",
    (45, 215),
    cv2.FONT_HERSHEY_SIMPLEX,
    6,
    (0, 0, 0),
    12,
    cv2.LINE_AA
)

processor = CharacterPreprocessor()

result = processor.preprocess(image)

stages = [
    ("Original", result["original"]),
    ("Grayscale", result["grayscale"]),
    ("Inverted", result["inverted"]),
    ("Threshold", result["binary"]),
    ("Cropped", result["cropped"]),
    ("Normalized", result["normalized"])
]

fig, axes = plt.subplots(
    2, 3,
    figsize=(12, 8)
)

for ax, (name, img) in zip(axes.flat, stages):

    ax.imshow(img, cmap="gray")
    ax.set_title(name)
    ax.axis("off")

fig.suptitle("InkSense - Preprocessing Pipeline")

fig.tight_layout(rect=[0, 0, 1, 0.94])

fig.savefig(
    OUTPUT / "pipeline.png",
    dpi=150
)

print("PREPROCESSING SUCCESSFUL")
print("Tensor shape:", result["tensor"].shape)
print("Bounding box:", result["bounding_box"])
print("Pixel minimum:", result["tensor"].min().item())
print("Pixel maximum:", result["tensor"].max().item())

plt.show()