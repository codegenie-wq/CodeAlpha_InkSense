import io
import os
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.main import app
from ml.preprocessing.document import crop_line, document_regions, prepare_document, rotate_boxes


def page():
    image = Image.new("RGB", (520, 340), (239, 237, 232))
    draw = ImageDraw.Draw(image)
    draw.rectangle((8, 8, 511, 331), outline=(24, 25, 30), width=4)
    for y in (67, 127, 187, 247, 307):
        draw.line((8, y, 511, y), fill=(132, 155, 185), width=2)
    for y in (90, 212):
        # A disconnected dot, a stroke crossing the nearest rule and a period.
        draw.rectangle((119, y+12, 127, y+52), fill=(19, 26, 63))
        draw.ellipse((119, y, 127, y+7), fill=(19, 26, 63))
        draw.rectangle((150, y+10, 157, y+48), fill=(19, 26, 63))
        draw.ellipse((171, y+39, 178, y+46), fill=(19, 26, 63))
    return image


def test_cleaning_uses_native_resolution_and_keeps_disconnected_ink():
    original = page()
    result = prepare_document(original)
    assert result.image.size == original.size
    assert all(result.frame)
    assert result.rules >= 4
    pixels = np.asarray(result.image)
    assert pixels[127, 80] > 240
    assert pixels[127, 122] < 130
    assert pixels[93, 123] < 130
    assert pixels[132, 174] < 130
    assert pixels[141, 123] < 130
    boxes = document_regions(result.mask)
    assert len(boxes) == 2
    assert boxes[0][1] <= 90 < 142 <= boxes[0][3] < boxes[1][1]
    padded = np.asarray(crop_line(result, boxes[0]))
    assert np.all(padded[0] == 255) and np.all(padded[:, -1] == 255)


def test_ruled_deskew_and_manual_coordinates():
    image = page().rotate(2.8, Image.Resampling.BICUBIC, fillcolor=(239, 237, 232))
    result = prepare_document(image)
    assert 2 < abs(result.angle) < 4
    assert len(document_regions(result.mask)) == 2
    mapped = rotate_boxes([[90, 85, 200, 145]], image.size, result.angle)
    assert len(mapped) == 1
    assert 0 <= mapped[0][0] < mapped[0][2] <= image.width
    assert 0 <= mapped[0][1] < mapped[0][3] <= image.height


def test_blank_ruled_page_does_not_reach_ocr():
    blank = Image.new("L", (540, 330), 244)
    draw = ImageDraw.Draw(blank)
    for y in range(30, 310, 40):
        draw.line((0, y, 539, y), fill=152, width=2)
    buffer = io.BytesIO()
    blank.save(buffer, "PNG")
    with TestClient(app) as client:
        for route in ("/api/text/segments", "/api/text"):
            response = client.post(route, files={"file": ("blank.png", buffer.getvalue(), "image/png")})
            assert response.status_code == 422
        assert client.get("/api/health").json()["ocr"] == "lazy"


@pytest.mark.skipif(os.environ.get("INKSENSE_TEST_OCR") != "1", reason="Uses the cached TrOCR model")
def test_recovered_documents():
    raw = os.environ.get("INKSENSE_DOCUMENT_REGRESSION_DIR")
    if not raw:
        pytest.skip("Set INKSENSE_DOCUMENT_REGRESSION_DIR to the private recovered uploads")
    folder = Path(raw)
    cases = (
        (65, "line", "The quick brown fox jumps over the lazy dog ."),
        (67, "line", "InkSense can transcribe handwritten notes ."),
        (68, "page", "Please review the report\nbefore the final release ."),
        (69, "line", "Milk\nBread\nApples"),
        (69, "page", "Milk\nBread\nApples"),
    )
    with TestClient(app) as client:
        for identifier, layout, expected in cases:
            image = (folder / f"upload-{identifier}.png").read_bytes()
            response = client.post("/api/text", files={"file": ("sample.png", image, "image/png")},
                                   data={"layout": layout})
            assert response.status_code == 200
            result = response.json()
            if identifier == 69:
                assert result["text"].casefold() == expected.casefold()
            else:
                assert result["text"] == expected
            assert result["cleaned_preview"].startswith("data:image/webp;base64,")
            assert result["auto_page"] == (identifier == 69 and layout == "line")
