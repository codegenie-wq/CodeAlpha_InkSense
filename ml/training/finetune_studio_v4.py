"""Optional CPU fine-tuning candidate. Run after collecting labeled development data."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from ml.models.cnn import InkSenseCNN
from ml.preprocessing.character_v4 import CharacterPreprocessorV4

ROOT = Path(__file__).resolve().parents[2]
CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def augment(tensor):
    matrix = cv2.getRotationMatrix2D((13.5, 13.5), np.random.uniform(-8, 8), np.random.uniform(.86, 1.12))
    matrix[0, 1] += np.random.uniform(-.063, .063)
    matrix[:, 2] += np.random.uniform(-2, 2, size=2)
    ink = cv2.warpAffine(tensor.numpy()[0], matrix, (28, 28))
    if np.random.random() < .35:
        morph = cv2.erode if np.random.random() < .45 else cv2.dilate
        ink = .58 * ink + .42 * morph(ink, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
    ink += np.random.normal(0, .022, ink.shape).astype(np.float32)
    return torch.from_numpy(np.clip(ink, 0, 1))[None]


class DevelopmentSamples(Dataset):
    def __init__(self, root):
        self.items = [(path, index) for index, symbol in enumerate(CLASSES)
                      for path in sorted((root / "development" / f"u{ord(symbol):04x}").glob("*.png"))]
        self.processor = CharacterPreprocessorV4()

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label = self.items[index]
        with Image.open(path) as image:
            tensor = self.processor.preprocess(image)["tensor"][0]
        return augment(tensor), label


def selection(model, loader):
    labels, predictions = [], []
    model.eval()
    with torch.inference_mode():
        for x, y in loader:
            labels.extend(y.tolist())
            predictions.extend(model(x).argmax(dim=1).tolist())
    return float(f1_score(labels, predictions, labels=list(range(62)), average="macro", zero_division=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--samples", type=Path, default=ROOT / "runtime/studio-samples")
    parser.add_argument("--output", type=Path, required=True, help="A new directory outside the original experiment folders")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-train", type=int, default=45000, help="Seeded proportional subset per epoch")
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1 or args.max_train < 62:
        parser.error("Use positive epochs and threads and at least 62 training examples.")
    output = args.output.resolve()
    if (ROOT / "artifacts") in (output, *output.parents):
        parser.error("Choose a new output directory outside artifacts.")
    torch.manual_seed(42)
    np.random.seed(42)
    cv2.setNumThreads(1)
    torch.set_num_threads(min(4, args.threads))
    to_tensor = transforms.ToTensor()
    fixed = datasets.EMNIST(args.data, split="byclass", train=True,
                            transform=lambda image: to_tensor(image).transpose(-2, -1))
    varied = datasets.EMNIST(args.data, split="byclass", train=True,
                             transform=lambda image: augment(to_tensor(image).transpose(-2, -1).contiguous()))
    with np.load(ROOT / "artifacts/emnist_v2/split_indices.npz") as partition:
        train_indices = partition["train_indices"]
        validation = Subset(fixed, partition["val_indices"].tolist())
    samples = DevelopmentSamples(args.samples)
    counts = np.bincount(fixed.targets.numpy()[train_indices], minlength=62)
    if samples.items:
        counts += np.bincount([label for _, label in samples.items], minlength=62)
    weights = 1.0 / np.sqrt(counts)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights / weights.mean(), dtype=torch.float32))
    model = InkSenseCNN(62)
    model.load_state_dict(torch.load(ROOT / "artifacts/emnist_v3/best_model.pth", map_location="cpu", weights_only=True))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00012)
    validation_loader = DataLoader(validation, batch_size=128)
    output.mkdir(parents=True, exist_ok=False)
    baseline = best = selection(model, validation_loader)
    rng = np.random.default_rng(42)
    history = []
    for epoch in range(args.epochs):
        subset = rng.choice(train_indices, min(args.max_train, len(train_indices)), replace=False)
        training = ConcatDataset([Subset(varied, subset.tolist()), samples])
        model.train()
        for pixels, targets in DataLoader(training, batch_size=96, shuffle=True):
            optimizer.zero_grad()
            loss = criterion(model(pixels), targets)
            loss.backward()
            optimizer.step()
        score = selection(model, validation_loader)
        history.append({"epoch": epoch + 1, "validation_macro_f1": score})
        if score > best:
            best = score
            torch.save(model.state_dict(), output / "studio_candidate.pth")
        print(f"Epoch {epoch + 1}, validation macro F1 {score:.5f}. Baseline {baseline:.5f}", flush=True)
    (output / "metrics.json").write_text(json.dumps({"baseline_validation_macro_f1": baseline,
        "best_validation_macro_f1": best, "development_samples": len(samples),
        "history": history}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

