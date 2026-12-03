"""Compare the original document route and the cleaned route with one TrOCR checkpoint."""
import argparse
import base64
import io
import json
import os
import re
import textwrap
import time
import unicodedata
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont, ImageOps

from backend.images import line_regions
from backend.main import app


def png(image):
    data = io.BytesIO()
    image.save(data, "PNG")
    return data.getvalue()


def edit_distance(a, b):
    row = list(range(len(b)+1))
    for i, left in enumerate(a, 1):
        next_row = [i]
        for j, right in enumerate(b, 1):
            next_row.append(min(row[j]+1, next_row[-1]+1, row[j-1]+(left != right)))
        row = next_row
    return row[-1]


def score(expected, actual):
    expected, actual = (unicodedata.normalize("NFC", text) for text in (expected, actual))
    words = expected.split()
    chars_changed = edit_distance(expected, actual)
    words_changed = edit_distance(words, actual.split())
    reference_words, decoded_words = (re.findall(r"\w+(?:['’]\w+)*", value.casefold())
                                      for value in (expected, actual))
    lexical_edits = edit_distance(reference_words, decoded_words)
    return {"char_edits": chars_changed, "word_edits": words_changed,
            "lexical_word_edits": lexical_edits, "lexical_word_count": len(reference_words),
            "lexical_wer": lexical_edits / len(reference_words),
            "char_count": len(expected), "word_count": len(words),
            "cer": chars_changed / len(expected), "wer": words_changed / len(words)}


def simulate(text, *, font, ink, rules=False, frame=False, angle=0., gray=False):
    path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / font
    styled = ImageFont.truetype(str(path), 63)
    lines = text.splitlines()
    height = max(255, 88 + 112*len(lines))
    width = max(880, round(max(styled.getlength(line) for line in lines)) + 155)
    paper = (237, 233, 223) if gray else (255, 255, 255)
    image = Image.new("RGB", (width, height), paper)
    draw = ImageDraw.Draw(image)
    if gray:
        for x in range(width):
            delta = round(24*(x/width)**2)
            draw.line((x, 0, x, height-1), fill=tuple(c-delta for c in paper))
    if rules:
        for y in range(42, height-18, 56):
            draw.line((10 if frame else 0, y, width-(11 if frame else 1), y), fill=(124, 156, 193), width=2)
    if frame:
        draw.rectangle((13, 12, width-14, height-13), outline=(27, 25, 33), width=5)
    for i, line in enumerate(lines):
        draw.text((60 + i*7, 49+i*112), line, font=styled, fill=ink)
    return image.rotate(angle, Image.Resampling.BICUBIC, fillcolor=paper)


def fresh_cases():
    black, blue = (21, 20, 24), (25, 43, 111)
    return (
        ("plain-black", "Clouds drifted over the bay.", {"font": "segoesc.ttf", "ink": black}),
        ("ruled-blue", "The library closes at seven.", {"font": "LHANDW.TTF", "ink": blue, "rules": True}),
        ("ruled-border-list", "Peaches\nOats\nCheese", {"font": "segoesc.ttf", "ink": black, "rules": True, "frame": True}),
        ("plain-blue-note", "We booked a table for four.\nMeet me outside the cafe.", {"font": "segoesc.ttf", "ink": blue}),
        ("rotated-ruled-note", "Hang your coat by the stairs.\nThe kitchen window is open.", {"font": "LHANDW.TTF", "ink": black, "rules": True, "angle": 2.1, "gray": True}),
        ("rotated-shopping-list", "Limes\nRice\nCelery", {"font": "BRADHITC.TTF", "ink": blue, "rules": True, "frame": True, "angle": -2.8}),
        ("uncommon-words", "Quokka, feldspar, and sycamore.", {"font": "segoesc.ttf", "ink": blue, "rules": True, "gray": True}),
        ("punctuation-descenders", "Is it $2.75?\nYes, bring a bag!", {"font": "segoesc.ttf", "ink": black, "rules": True}),
        ("tilted-plain", "Drivers should use the side gate.", {"font": "BRADHITC.TTF", "ink": black, "angle": 3.4}),
    )


def original_route(engine, content, layout):
    start = time.perf_counter()
    with Image.open(io.BytesIO(content)) as decoded:
        image = ImageOps.exif_transpose(decoded).convert("RGB")
    boxes = line_regions(image) if layout == "page" else [[0, 0, *image.size]]
    lines = [engine.predict(image.crop(tuple(box))) for box in boxes] if len(boxes) <= 24 else []
    return {"text": "\n".join(lines), "boxes": boxes, "latency_ms": (time.perf_counter()-start)*1000}


def compare(client, engine, name, text, content, layout):
    before = original_route(engine, content, layout)
    res = client.post("/api/text", files={"file": (name + ".png", content, "image/png")}, data={"layout": layout})
    after = res.json()
    metadata = {key: after[key] for key in ("text", "boxes", "latency_ms", "cleanup", "auto_page") if key in after}
    record = {"id": name, "expected": text, "layout": layout,
              "before": {**before, **score(text, before["text"])},
              "after": {"http_status": res.status_code, **metadata, **score(text, after.get("text", ""))}}
    return record, after.get("cleaned_preview")


def panel(path, entries):
    montage = Image.new("RGB", (1200, 335*len(entries)), "#1d2531")
    draw = ImageDraw.Draw(montage)
    font = ImageFont.truetype("arial.ttf", 16)
    for i, (content, preview, record) in enumerate(entries):
        y = i*335
        draw.text((18, y+6), f"{record['id']} | Original", fill="white", font=font)
        draw.text((612, y+6), f"Cleaned | {record['layout']} request", fill="white", font=font)
        original = Image.open(io.BytesIO(content)).convert("RGB")
        cleaned = Image.open(io.BytesIO(base64.b64decode(preview.split(",", 1)[1]))).convert("RGB")
        for j, im in enumerate((original, cleaned)):
            coords = record["before" if not j else "after"]["boxes"]
            scale = (im.width/original.width, im.height/original.height)
            im = im.copy()
            boxes = ImageDraw.Draw(im)
            for x1, y1, x2, y2 in coords:
                boxes.rectangle((x1*scale[0], y1*scale[1], x2*scale[0]-1, y2*scale[1]-1),
                                outline=(46, 137, 248), width=max(1, im.width//550))
            montage.paste(ImageOps.contain(im, (570, 255)), (18+j*594, y+30))
        for j, version in enumerate(("before", "after")):
            line = record[version]["text"].replace("\n", " / ")
            draw.text((18+j*594, y+290), "\n".join(textwrap.wrap(line, 66)[:2]), fill="white", font=font)
    montage.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--history", type=Path, help="Private folder with recovered original uploads")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from ml.recognition.text_engine import TextRecognitionEngine

    with TestClient(app) as client:
        engine = TextRecognitionEngine()
        app.state.text_engine = engine
        engine.predict(Image.new("RGB", (280, 80), "white"))
        recovered, held_out, gallery = [], [], []
        if args.history:
            targets = (
                (65, "The quick brown fox jumps over the lazy dog.", "line"),
                (67, "InkSense can transcribe handwritten notes.", "line"),
                (68, "Please review the report\nbefore the final release.", "page"),
                (69, "Milk\nBread\nApples", "line"),
                (69, "Milk\nBread\nApples", "page"),
            )
            for identifier, expected, layout in targets:
                content = (args.history / f"upload-{identifier}.png").read_bytes()
                record, preview = compare(client, engine, f"history-{identifier}-{layout}", expected, content, layout)
                recovered.append(record)
                if preview and (identifier, layout) != (69, "page"):
                    gallery.append((content, preview, record))
        for name, expected, style in fresh_cases():
            content = png(simulate(expected, **style))
            layout = "page" if "\n" in expected else "line"
            record, _ = compare(client, engine, name, expected, content, layout)
            held_out.append(record)
        report = {"recovered": recovered, "held_out_synthetic": held_out}
        (args.out / "transcription-results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if gallery:
            panel(args.out / "comparison.png", gallery)
        for row in [*recovered, *held_out]:
            print(row["id"], "|", repr(row["before"]["text"]), "=>", repr(row["after"].get("text")), flush=True)


if __name__ == "__main__":
    main()
