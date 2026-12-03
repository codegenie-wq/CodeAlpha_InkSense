"""Re-evaluate selected saved drawings from the local SQLite history."""
import argparse
import base64
import io
import json
import sqlite3
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from ml.evaluation.benchmark_studio import CLASSES, diagnostic_sheet, idx_reference, shape
from ml.recognition.engine import RecognitionEngine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="+", help="History IDs and independently assigned labels, e.g. 12:H")
    parser.add_argument("--history", type=Path, default=Path("runtime/history.sqlite3"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("runtime/v4-benchmark"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    engine = RecognitionEngine()
    references = dict(idx_reference(args.data))
    results, panels = [], []
    with sqlite3.connect(args.history.resolve().as_uri() + "?mode=ro", uri=True) as db:
        for entry in args.records:
            record, label = entry.split(":", 1)
            if len(label) != 1 or label not in CLASSES:
                parser.error(f"Invalid character label for history record {record}.")
            row = db.execute("SELECT payload FROM history WHERE id=? AND kind='character'", (int(record),)).fetchone()
            if not row:
                parser.error(f"Character drawing {record} is unavailable.")
            saved = json.loads(row[0])
            source = saved.get("preprocessing", {}).get("grayscale")
            if not source:
                parser.error(f"History record {record} has no saved grayscale input.")
            with Image.open(io.BytesIO(base64.b64decode(source.split(",", 1)[1]))) as decoded:
                image = decoded.convert("RGB")
            report = {"record": int(record), "expected": label, "dimensions": image.size,
                      "nonwhite_bottom_pixels": int((np.asarray(image)[-1, :, 0] < 200).sum()), "profiles": {}}
            tensors = {}
            for profile in ("baseline", "production", "v4", "baseline_tta", "v4_tta", "v4_stroke"):
                result = engine.predict(image, "all", "v4_production" if profile == "production" else profile)
                pixels = result["preprocessing"]["normalized"]
                tensors[profile] = pixels
                report["profiles"][profile] = {"prediction": result["prediction"], "confidence": result["confidence"],
                    "candidates": result["alternatives"], "shape": shape(pixels), "latency_ms": result["latency_ms"]}
            panels.append((f"{label} / saved input", image, tensors["baseline"], tensors["production"], references.get(label)))
            results.append(report)
    diagnostic_sheet(panels, args.output / "reported-drawings-local.png")
    (args.output / "reported-drawings-local.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

