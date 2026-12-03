import io
import json
import os
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.main import app
from ml.preprocessing.scan import clean_scan


def glyph_page():
    page = Image.new("L", (180, 150), 240)
    draw = ImageDraw.Draw(page)
    draw.rectangle((75, 62, 83, 116), fill=22)
    draw.ellipse((75, 39, 83, 47), fill=22)
    return page


def payload(image):
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


@pytest.mark.parametrize("transpose", [False, True])
def test_rule_cleanup_preserves_crossings_and_disconnected_ink(transpose):
    page = glyph_page()
    draw = ImageDraw.Draw(page)
    for y in (29, 70, 103, 125):
        draw.line((0, y, 179, y), fill=179, width=2)
    # Restore the original darker stroke across the two in-glyph rules.
    draw.rectangle((75, 62, 83, 116), fill=22)
    source = np.asarray(page).T if transpose else np.asarray(page)
    cleanup = clean_scan(source)
    assert cleanup.lines == ((0, 4) if transpose else (4, 0))
    assert np.array_equal(cleanup.image, np.asarray(glyph_page()).T if transpose else np.asarray(glyph_page()))
    assert np.array_equal(clean_scan(source, "frame").image, source)


@pytest.mark.parametrize("transpose", [False, True])
def test_tight_edge_strokes_are_preserved(transpose):
    ink = np.full((100, 120), 248, dtype=np.uint8)
    ink[:5] = 15
    ink[:83, 57:63] = 15
    source = ink.T if transpose else ink
    cleanup = clean_scan(source)
    assert not cleanup.changed
    assert np.array_equal(cleanup.image, source)


def test_frame_removal_has_source_pixel_offsets():
    page = glyph_page()
    ImageDraw.Draw(page).rectangle((0, 0, 179, 149), outline=18, width=5)
    cleanup = clean_scan(page)
    assert cleanup.trim == (6, 6, 6, 6)
    assert np.array_equal(cleanup.image, np.asarray(glyph_page())[6:-6, 6:-6])


@pytest.fixture(scope="module")
def scan_client():
    with TestClient(app) as client:
        yield client


def upload(client, content, **fields):
    return client.post("/api/predict", data=fields, files={"file": ("sample.png", content, "image/png")})


def test_write_retains_legacy_input_and_scan_remaps_box(scan_client):
    page = glyph_page()
    ImageDraw.Draw(page).rectangle((0, 0, 179, 149), outline=18, width=5)
    content = payload(page)
    results = [upload(scan_client, content, **fields) for fields in (
        {}, {"scan_cleanup": "off"}, {"kind": "character"}, {"kind": "character", "scan_cleanup": "off"})]
    assert all(result.status_code == 200 for result in results)
    scan, off, write, write_off = (result.json() for result in results)
    assert scan["scan_cleanup"]["trim"] == [6, 6, 6, 6]
    assert scan["dimensions"] == [180, 150]
    assert scan["bounding_box"] == [75, 39, 9, 78]
    assert "cleaned" in scan["preprocessing"]
    assert "scan_cleanup" not in write
    for field in ("normalized_input", "alternatives", "bounding_box", "preprocessing"):
        assert write[field] == write_off[field] == off[field]
    assert scan["normalized_input"] != off["normalized_input"]


@pytest.mark.parametrize("paper", ["frame", "horizontal", "vertical"])
def test_blank_scan_artifacts_are_rejected(scan_client, paper):
    page = Image.new("L", (180, 150), 245)
    draw = ImageDraw.Draw(page)
    if paper == "frame":
        draw.rectangle((0, 0, 179, 149), outline=19, width=4)
    elif paper == "horizontal":
        for y in (24, 47, 68, 91, 113, 135):
            draw.line((0, y, 179, y), fill=181, width=2)
    else:
        for x in (24, 48, 72, 96, 120, 144):
            draw.line((x, 0, x, 149), fill=181, width=2)
    assert upload(scan_client, payload(page)).status_code == 422


def test_recovered_user_screenshots(scan_client):
    local = os.environ.get("INKSENSE_SCAN_REGRESSION_DIR")
    if not local:
        pytest.skip("Set INKSENSE_SCAN_REGRESSION_DIR to the private recovered screenshot directory")
    folder = Path(local)
    rows = json.loads((folder / "source.json").read_text(encoding="utf-8-sig"))
    assert len(rows) == 6
    for row in rows:
        data = (folder / f"upload-{row['id']}.png").read_bytes()
        before = upload(scan_client, data, scan_cleanup="off").json()
        after = upload(scan_client, data).json()
        assert before["prediction"] == row["history"]["prediction"], row["id"]
        assert before["confidence"] == pytest.approx(row["history"]["confidence"], abs=1e-5)
        assert after["prediction"] == row["label"], row["id"]

