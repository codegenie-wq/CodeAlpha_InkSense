"""Reproduce the application-input regression benchmark without training."""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from ml.recognition.engine import RecognitionEngine

CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
PROFILES = ("baseline", "production", "baseline_tta", "v4", "v4_tta", "v4_stroke", "v4_stroke_tta")
FONTS = (("segoepr.ttf", "dev"), ("comic.ttf", "dev"), ("segoesc.ttf", "holdout"), ("calibrii.ttf", "holdout"))


def synthetic_cases():
    fonts = Path("C:/Windows/Fonts")
    for filename, split in FONTS:
        font = ImageFont.truetype(str(fonts / filename), 170)
        for label in CLASSES:
            box = font.getbbox(label)
            for index, (size, pen, offset) in enumerate((
                ((640, 400), -1, (.22, .31)), ((290, 215), 0, (.3, .18)), ((852, 460), 4, (.66, .50))
            )):
                image = Image.new("RGBA", size)
                # Minimum and maximum thickness use controlled grayscale morphology.
                glyph = Image.new("L", (box[2]-box[0]+32, box[3]-box[1]+32))
                ImageDraw.Draw(glyph).text((16-box[0], 16-box[1]), label, font=font, fill=255)
                mask = np.asarray(glyph)
                if pen:
                    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5 if pen < 0 else 7,) * 2)
                    mask = cv2.erode(mask, kernel) if pen < 0 else cv2.dilate(mask, kernel)
                glyph = Image.fromarray(mask)
                glyph.thumbnail(size, Image.Resampling.LANCZOS)
                x = min(round(size[0] * offset[0]), size[0]-glyph.width)
                y = min(round(size[1] * offset[1]), size[1]-glyph.height)
                image.paste((18, 22, 29, 255), (x, y, x+glyph.width, y+glyph.height), glyph)
                yield label, image, f"{filename}:{label}:{index}", split


def scan_cases():
    for label, image, tag, split in synthetic_cases():
        if not tag.endswith(":1"):
            continue
        width, height = image.size
        alpha = np.asarray(image)[..., 3] / 255
        backdrop = (104 if split == "dev" else 111) + np.linspace(-21, 21, width)[None, :]
        values = np.uint8(np.clip((1 - alpha) * backdrop + alpha * 16, 0, 255))
        values[5, width - 7] = 16
        values[height - 6, 6] = 16
        yield label, Image.fromarray(values).convert("RGBA"), tag + ":paper", split


def idx_reference(data):
    raw = data / "EMNIST/raw"
    labels_path = raw / "emnist-byclass-train-labels-idx1-ubyte"
    images_path = raw / "emnist-byclass-train-images-idx3-ubyte"
    if not labels_path.is_file() or not images_path.is_file():
        return
    labels = labels_path.read_bytes()[8:]
    take = Counter()
    with images_path.open("rb") as images:
        # Reference images come from the saved stratified validation partition.
        with np.load(Path(__file__).resolve().parents[2] / "artifacts/emnist_v2/split_indices.npz") as indices:
            selection = sorted(indices["val_indices"].tolist())
        for index in selection:
            label = CLASSES[labels[index]]
            if take[label] == 6:
                continue
            images.seek(16 + index * 784)
            glyph = Image.frombytes("L", (28, 28), images.read(784)).transpose(Image.Transpose.TRANSPOSE)
            yield label, glyph
            take[label] += 1
            if sum(take.values()) == 372:
                break


def captured_cases(root, split):
    for item in sorted((root / split).glob("*/*.png")):
        folder = item.parent.name
        try:
            label = chr(int(folder[1:], 16)) if folder.startswith("u") and len(folder) == 5 else folder
        except ValueError:
            continue
        if label in CLASSES and len(label) == 1:
            with Image.open(item) as image:
                yield label, image.convert("RGBA"), item.stem, split


def shape(image):
    img = np.asarray(image, dtype=np.uint8)
    active = np.uint8(img > 50)
    _, _, w, h = cv2.boundingRect(active)
    m = cv2.moments(img)
    distance = cv2.distanceTransform(active, cv2.DIST_L2, 3)
    return [float(active.mean()), float(np.percentile(distance[active > 0], 85)) if active.any() else 0,
            round(m["m10"]/max(m["m00"], 1), 3),
            round(m["m01"]/max(m["m00"], 1), 3), w, h]


def score(rows, expected):
    predicted = [row["prediction"] for row in rows]
    labels = sorted(set(expected))
    precision, recall, f1, count = precision_recall_fscore_support(expected, predicted, labels=labels, zero_division=0)
    wrong = [row for row, label in zip(rows, expected) if row["prediction"] != label]
    return {
        "samples": len(rows), "accuracy": accuracy_score(expected, predicted),
        "macro_f1": float(np.mean(f1)),
        "top3": sum(label in row["top"][:3] for label, row in zip(expected, rows)) / len(rows),
        "median_ms": median(row["ms"] for row in rows),
        "p95_ms": float(np.percentile([row["ms"] for row in rows], 95)),
        "review": {
            flag: {"samples": len(bucket), "correct": sum(row["prediction"] == row["label"] for row in bucket)}
            for flag in ("confident", "review", "uncertain")
            if (bucket := [row for row in rows if row["status"] == flag])
        },
        "per_class": {key: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(n)}
                      for key, p, r, f, n in zip(labels, precision, recall, f1, count)},
        "failure_examples": sorted(wrong, key=lambda entry: -entry["confidence"])[:15],
    }


def diagnostic_sheet(items, out):
    sheet = Image.new("RGB", (790, 50 + len(items) * 110), "#FAF8F3")
    draw = ImageDraw.Draw(sheet)
    headers = ("Expected / fixture", "Application export", "V3 tensor", "V4 tensor", "EMNIST example")
    starts = (14, 170, 395, 520, 642)
    for x, title in zip(starts, headers):
        draw.text((x, 16), title, fill="#20364D")
    for index, (title, original, before, after, reference) in enumerate(items):
        y = 46 + index * 110
        draw.text((14, y + 12), title, fill="#303238")
        rgba = original.convert("RGBA")
        thumb = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
        thumb.thumbnail((202, 96), Image.Resampling.LANCZOS)
        sheet.paste(thumb, (170, y))
        for x, pixels in zip(starts[2:], (before, after, reference)):
            if pixels is not None:
                picture = ImageOps.invert(Image.fromarray(np.asarray(pixels)))
                sheet.paste(picture.resize((92, 92), Image.Resampling.NEAREST), (x, y))
    sheet.save(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--samples", type=Path, default=Path("runtime/studio-samples"))
    parser.add_argument("--output", type=Path, default=Path("runtime/v4-benchmark"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    engine = RecognitionEngine()
    reference = list(idx_reference(args.data))
    first = dict(reference)
    browser_root = args.samples / "browser"
    # Browser fixtures are synthetic by provenance even though they use actual pointer events.
    browser = list(captured_cases(args.samples, "browser")) if browser_root.exists() else []
    cohorts = {"synthetic": list(synthetic_cases()),
               "synthetic_scan": list(scan_cases()),
               "human_development": list(captured_cases(args.samples, "development")),
               "human_heldout": list(captured_cases(args.samples, "heldout")),
               "browser_synthetic": browser}
    results = {
        "shape_fields": ["foreground_ratio_at_50", "stroke_radius_p85_px",
                         "center_x", "center_y", "width_px", "height_px"],
        "reference": {"samples": len(reference), "shape_median": np.median(
            [shape(glyph) for _, glyph in reference], axis=0).tolist() if reference else None},
    }
    sheet = []
    for cohort, cases in cohorts.items():
        if not cases:
            results[cohort] = {"samples": 0}
            continue
        groups = {}
        for label, image, tag, split in cases:
            destination = groups.setdefault(split, {profile: [] for profile in PROFILES})
            before, after = None, None
            for profile in PROFILES:
                try:
                    prediction = engine.predict(image, "all", "v4_production" if profile == "production" else profile)
                except ValueError:
                    destination[profile].append({"prediction": "?", "confidence": 0,
                                                 "status": "uncertain", "top": [], "ms": 0,
                                                 "label": label, "id": tag})
                    continue
                normalized = prediction["preprocessing"]["normalized"]
                if profile == "baseline":
                    before = normalized
                if profile == "production":
                    after = normalized
                destination[profile].append({
                    "id": tag, "label": label, "prediction": prediction["prediction"],
                    "top": [item["character"] for item in prediction["alternatives"]],
                    "confidence": prediction["confidence"], "status": prediction["status"],
                    "ms": prediction["latency_ms"], "shape": shape(normalized),
                })
            if cohort == "browser_synthetic" or (cohort == "synthetic_scan" and label in "H4b" and tag.startswith("segoepr")) or (cohort == "synthetic" and tag in {
                f"segoepr.ttf:{label}:0", f"segoepr.ttf:{label}:2"} and label in "H4bij"):
                sheet.append((tag, image, before, after, first.get(label)))
        results[cohort] = {}
        for split, profiles in groups.items():
            results[cohort][split] = {}
            for profile, rows in profiles.items():
                report = score(rows, [row["label"] for row in rows])
                shapes = [row["shape"] for row in rows if "shape" in row]
                report["shape_median"] = np.median(shapes, axis=0).tolist() if shapes else None
                results[cohort][split][profile] = report
                print(cohort, split, profile, len(rows), round(report["accuracy"], 4),
                      round(report["macro_f1"], 4), round(report["median_ms"], 2), flush=True)
    diagnostic_sheet(sheet[:24], args.output / "input-diagnostics.png")
    (args.output / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()

