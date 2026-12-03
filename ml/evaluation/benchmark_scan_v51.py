"""Paired Scan evaluation using actual browser-default API settings."""
import argparse
import base64
import hashlib
import io
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont, ImageOps
from sklearn.metrics import f1_score

from backend.main import app

ROOT = Path(__file__).resolve().parents[2]
DEMOS = ROOT / "assets/demos"
SYMBOLS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
CASES = ("frame", "horizontal rules", "vertical rules", "gray shadow", "thin", "thick", "rotated", "off-center")
SETTINGS = (("before", {"scan_cleanup": "off"}), ("after", {}))


def png(image):
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def scan(client, content, options=None, *, diagnostics=False, name="glyph.png"):
    start = time.perf_counter()
    response = client.post("/api/predict", data={"diagnostics": str(diagnostics).lower(), **(options or {})},
                           files={"file": (name, content, "image/png")})
    return response.status_code, response.json(), (time.perf_counter() - start) * 1000


def measurement(status, result, elapsed):
    return {"http_status": status, "api_ms": elapsed,
            **{k: result[k] for k in ("prediction", "confidence", "alternatives", "latency_ms", "model", "status",
                                      "input_profile", "scan_cleanup", "bounding_box", "threshold", "foreground_ratio",
                                      "stroke_adjustment") if k in result}}


def pair(client, name, label, content):
    return {"name": name, "label": label, **{
        version: measurement(*scan(client, content, options)) for version, options in SETTINGS}}


def metrics(rows):
    labels = [row["label"] for row in rows]
    out = {"n": len(rows)}
    if not rows:
        return out
    for version, _ in SETTINGS:
        values = [row[version] for row in rows]
        outputs = [value.get("prediction", "") for value in values]
        count = sum(a == b for a, b in zip(outputs, labels))
        out[version] = {
            "correct": count, "accuracy": count / len(rows),
            "macro_f1": f1_score(labels, outputs, labels=sorted(set(labels)), average="macro", zero_division=0),
            "top3": sum(label in [option["character"] for option in value.get("alternatives", [])[:3]]
                        for label, value in zip(labels, values)) / len(labels),
            "api_median_ms": float(np.median([v["api_ms"] for v in values])),
            "api_p95_ms": float(np.percentile([v["api_ms"] for v in values], 95)),
        }
    return out


def source_glyphs(data, dataset, split, seed, per_class, exclude):
    if dataset == "MNIST":
        letters = SYMBOLS[:10]
        raw = data / "MNIST/raw"
        prefix = "t10k" if split == "test" else "train"
    else:
        letters = SYMBOLS
        raw = data / "EMNIST/raw"
        prefix = f"emnist-byclass-{split}"
    label_file = raw / f"{prefix}-labels-idx1-ubyte"
    labels = np.memmap(label_file, dtype=np.uint8, mode="r", offset=8)
    images = np.memmap(raw / f"{prefix}-images-idx3-ubyte", dtype=np.uint8, mode="r", offset=16,
                       shape=(len(labels), 28, 28))
    rng = np.random.default_rng(seed)
    for code, label in enumerate(letters):
        candidates = np.flatnonzero(labels == code)
        candidates = [index for index in candidates if int(index) not in exclude]
        for index in rng.choice(candidates, per_class, replace=False):
            pixels = np.asarray(images[index])
            if dataset != "MNIST":
                pixels = pixels.T
            yield int(index), label, Image.fromarray(pixels)


def paper(glyph, case="clean", variant=0):
    glyph = glyph.crop(glyph.getbbox())
    glyph.thumbnail((28, 28))
    scale = 108 / max(glyph.size)
    glyph = glyph.resize(tuple(round(i * scale) for i in glyph.size), Image.Resampling.BICUBIC)
    kernel = np.ones((3, 3), np.uint8)
    if case in {"thin", "thick"}:
        image = np.asarray(glyph)
        strokes = cv2.erode(image, kernel, iterations=2) if case == "thin" else cv2.dilate(image, kernel, iterations=3)
        glyph = Image.fromarray(strokes)
    if case == "rotated":
        glyph = glyph.rotate(13 if variant % 2 else -17, Image.Resampling.BICUBIC, expand=True)
    background = np.full((170, 202), 245, np.uint8)
    if case == "gray shadow":
        x = np.linspace(128, 225, 202) if variant % 2 else np.linspace(227, 132, 202)
        background[:] = x.astype(np.uint8)
    page = Image.fromarray(background)
    draw = ImageDraw.Draw(page)
    if case == "horizontal rules":
        for y in range(27 + variant % 8, 157, 29):
            draw.line((0, y, 201, y), fill=184, width=2)
    if case == "vertical rules":
        for x in range(25 + variant % 6, 197, 33):
            draw.line((x, 0, x, 169), fill=177, width=2)
    x, y = (202-glyph.width)//2, (170-glyph.height)//2
    if case == "off-center":
        x, y = 7, 5
    page.paste(24, (x, y, x+glyph.width, y+glyph.height), glyph)
    if case == "frame":
        for side in (0, 1, 2, 3) if variant % 2 else (0, 3):
            rectangles = [(0, 0, 201, 4), (0, 165, 201, 169), (0, 0, 3, 169), (198, 0, 201, 169)]
            draw.rectangle(rectangles[side], fill=20)
    return png(page)


def verify_demos(client, manifest):
    rows = []
    items = manifest["items"]
    assert {x["filename"] for x in items} == {p.relative_to(DEMOS).as_posix() for p in DEMOS.rglob("*.png")}
    for item in items:
        name, label = item["filename"], item["expected"]
        path = DEMOS / name
        content = path.read_bytes()
        assert hashlib.sha256(content).hexdigest() == item["sha256"], name
        if name.startswith("document-transcription/"):
            response = client.post("/api/text", data={"layout": item["mode"]},
                                   files={"file": (path.name, content, "image/png")})
            result = response.json()
            item.update(http_status=response.status_code, actual=result.get("text"),
                        model=result.get("model"), detected_lines=len(result.get("lines", [])),
                        correct=result.get("text") == label)
            probe = measurement(*scan(client, content, diagnostics=True, name=path.name))
            item["scan_default"] = {
                "mode": "all", "http_status": probe["http_status"], "actual": probe.get("prediction"),
                "confidence": probe.get("confidence"), "alternatives": probe.get("alternatives", []),
                "preprocessing": {"profile": probe.get("input_profile"), "cleanup": probe.get("scan_cleanup")},
                "expected": None, "correct": None, "applicable": False,
            }
            continue
        before = measurement(*scan(client, content, {"scan_cleanup": "off"}, diagnostics=True, name=path.name))
        after = measurement(*scan(client, content, diagnostics=True, name=path.name))
        rows.append({"name": name, "label": label, "before": before, "after": after})
        if item["mode"] == "digits" or item.get("digits_only"):
            item["digits_only"] = measurement(*scan(client, content, {"mode": "digits"}, diagnostics=True, name=path.name))
            item["digits_only"].pop("api_ms")
            item["digits_only"].pop("latency_ms", None)
        for key in ("confidence", "alternatives", "model", "review_status"):
            item.pop(key, None)
        item.update(mode="all", http_status=after["http_status"], actual=after.get("prediction"),
                    correct=after.get("prediction") == label and after["http_status"] == (422 if label is None else 200),
                    preprocessing={"profile": after.get("input_profile"), "cleanup": after.get("scan_cleanup")})
        if after["http_status"] == 200:
            item.update(confidence=after["confidence"], model=after["model"], alternatives=after["alternatives"],
                        review_status=after["status"])
    manifest.update(api_release="v5.1",
                    verification="Original PNG bytes uploaded through the production Scan endpoint with All 62 "
                                 "characters and Automatic cleanup. Document images use their listed OCR layouts. "
                                 "Demo examples were selected for recording; they do not estimate general accuracy.")
    return rows


def decode_stage(result, stage):
    return Image.open(io.BytesIO(base64.b64decode(result["preprocessing"][stage].split(",")[-1]))).convert("RGB")


def case_comparison(client, folder, demo_hashes):
    sources = json.loads((folder / "source.json").read_text(encoding="utf-8-sig"))
    rows = []
    montage = Image.new("RGB", (1115, 52 + len(sources) * 210), "#151b26")
    draw = ImageDraw.Draw(montage)
    font = ImageFont.truetype("arial.ttf", 15)
    draw.text((14, 14), "Scan  |  Exact screenshot inputs, original V5 and V5.1", fill="white", font=font)
    for row_index, source in enumerate(sources):
        label, history_id = source["label"], source["id"]
        image = folder / f"upload-{history_id}.png"
        content = image.read_bytes()
        fingerprint = hashlib.sha256(content).hexdigest()
        variants = [
            ("before", {"scan_cleanup": "off"}),
            ("after", {}),
            ("v3_baseline", {"profile": "baseline", "scan_cleanup": "off"}),
            ("v3_v4_existing", {"profile": "v4_production", "scan_cleanup": "off"}),
            ("v3_updated", {"profile": "v4_production"}),
        ]
        if label.isdigit():
            variants += [("mnist_before", {"mode": "digits", "scan_cleanup": "off"}),
                         ("mnist_after", {"mode": "digits"})]
        case = {"name": str(history_id), "label": label, "sha256": fingerprint,
                "matches_demo_bytes": fingerprint in demo_hashes}
        top = 50 + row_index * 210
        draw.text((14, top), f"History {history_id}  |  Expected {label}", fill="white", font=font)
        for version, options in variants:
            diagnostic = version in {"before", "after"}
            status, result, elapsed = scan(client, content, options, diagnostics=diagnostic)
            case[version] = measurement(status, result, elapsed)
            if diagnostic:
                side = 246 if version == "before" else 676
                scores = "  ".join(f"{x['character']} {x['confidence']:.1%}" for x in result["alternatives"])
                draw.text((side, top), f"{version.capitalize()}  {scores}", fill="#e2ecfd", font=font)
                for col, stage in enumerate(("binary", "cropped", "normalized")):
                    left = side + col * 143
                    render = ImageOps.contain(decode_stage(result, stage), (132, 125), Image.Resampling.NEAREST)
                    montage.paste(render, (left, top+47))
                    draw.text((left, top+23), stage.capitalize(), fill="#b8c7dd", font=font)
        original = ImageOps.contain(Image.open(image).convert("RGB"), (220, 125))
        draw.text((14, top+23), "Original upload", fill="#b8c7dd", font=font)
        montage.paste(original, (14, top+47))
        rows.append(case)
    montage.save(folder / "comparison.png")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--history-source", type=Path)
    parser.add_argument("--local-samples", type=Path)
    parser.add_argument("--write-manifest", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = DEMOS / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    cohorts, blanks = {}, {}
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    with TestClient(app) as client:
        demo = verify_demos(client, manifest)
        cohorts["curated demo character originals"] = [r for r in demo if r["label"] and
                                                         r["name"].startswith("character-scan/")]
        blanks["demo blank"] = next(r for r in demo if r["label"] is None)
        for dataset, key in (("MNIST", "MNIST"), ("EMNIST", "EMNIST ByClass")):
            exclusions = {item["provenance"]["idx_index_zero_based"] for item in manifest["items"]
                          if item["provenance"].get("dataset") == key}
            heldout = list(source_glyphs(args.data, dataset, "test", 51, 2, exclusions))
            cohorts[f"{dataset} official test clean"] = [
                pair(client, str(idx), label, paper(glyph)) for idx, label, glyph in heldout]
            for split, examples in (("development", list(source_glyphs(args.data, dataset, "train", 519, 2, set()))),
                                    ("held-out", heldout)):
                previous = app.state.engine.processors["v4_stroke"]
                comparisons = {"standard V4": [], "adaptive stroke V4": []}
                for i, (idx, label, glyph) in enumerate(examples):
                    # Seed and source splits are independent of the reported screenshots.
                    rng = np.random.default_rng(i + (40 if split == "development" else 90))
                    case = CASES[int(rng.integers(len(CASES)))]
                    content = paper(glyph, case, i)
                    row = pair(client, f"{idx} {case}", label, content)
                    comparisons["adaptive stroke V4"].append(row)
                    if split == "development":
                        app.state.engine.processors["v4_stroke"] = app.state.engine.processors["v4"]
                        try:
                            other = measurement(*scan(client, content))
                        finally:
                            app.state.engine.processors["v4_stroke"] = previous
                        comparisons["standard V4"].append({**row, "after": other})
                cohorts[f"{dataset} simulated paper {split}"] = comparisons["adaptive stroke V4"]
                if split == "development":
                    cohorts[f"{dataset} simulated paper development, standard V4 candidate"] = comparisons["standard V4"]
        font = ImageFont.truetype("segoesc.ttf", 100)
        synthetic = []
        for index, label in enumerate("247AHRbijt"):
            glyph = Image.new("L", (160, 160))
            ImageDraw.Draw(glyph).text((20, 0), label, fill=255, font=font)
            synthetic.append(pair(client, f"Segoe Script {label}", label, paper(glyph, CASES[index % len(CASES)], index)))
        cohorts["synthetic handwriting-style glyphs"] = synthetic
        for name in ("plain", "framed", "ruled"):
            blank = Image.new("L", (202, 170), 245)
            draw = ImageDraw.Draw(blank)
            if name == "framed":
                draw.rectangle((0, 0, 201, 169), outline=20, width=6)
            elif name == "ruled":
                for y in (28, 56, 84, 112, 140):
                    draw.line((0, y, 201, y), fill=176, width=2)
            blanks[name] = pair(client, name, None, png(blank))
        if args.local_samples:
            for split in ("development", "heldout"):
                cohorts[f"local opt-in {split}"] = [
                    pair(client, path.stem, chr(int(path.parent.name[1:], 16)), path.read_bytes())
                    for path in sorted((args.local_samples / split).glob("u*/*.png"))]
        if args.history_source:
            cohorts["reported screenshots (selected regressions)"] = case_comparison(
                client, args.history_source, {r["sha256"] for r in manifest["items"]})
    if args.write_manifest:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    grouped = {f"simulated {split} / {case}": [
        row for dataset in ("MNIST", "EMNIST") for row in cohorts[f"{dataset} simulated paper {split}"]
        if row["name"].endswith(" " + case)] for split in ("development", "held-out") for case in CASES}
    summary = {key: metrics(rows) for key, rows in {**cohorts, **grouped}.items()}
    report = {"summary": summary, "cohorts": cohorts, "blanks": blanks, "demo_scan": demo}
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

