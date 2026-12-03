import io
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.main import app
from ml.preprocessing.character_v4 import CharacterPreprocessorV4
from ml.recognition.engine import RecognitionEngine


def png(image):
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def draw_h(background=100):
    image = Image.new("L", (320, 220), background)
    draw = ImageDraw.Draw(image)
    draw.line(((90, 55), (90, 173)), fill=18, width=10)
    draw.line(((162, 55), (162, 173)), fill=18, width=10)
    draw.line(((90, 109), (162, 109)), fill=18, width=10)
    return image


def test_midgray_background_is_not_foreground():
    image = draw_h().convert("RGB")
    assert RecognitionEngine.input_profile(image) == "v4"
    result = CharacterPreprocessorV4().preprocess(image)
    x, y, width, height = result["bounding_box"]
    assert 80 < x < 95 and 47 < y < 60
    assert 75 < width < 90 and 110 < height < 131
    assert .02 < result["foreground_ratio"] < .10


def test_dot_survives_and_far_dust_is_ignored():
    image = Image.new("L", (180, 145), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((96, 58, 102, 113), fill=0)
    draw.ellipse((95, 38, 103, 46), fill=0)
    draw.point((4, 3), fill=0)
    result = CharacterPreprocessorV4().preprocess(image)
    normalized = result["normalized"]
    count, _, _, _ = cv2.connectedComponentsWithStats(np.uint8(normalized > 70))
    assert count == 3
    assert result["bounding_box"][0] >= 94


@pytest.mark.parametrize("width", [3, 38])
def test_stroke_widths_preserve_tensor_resolution_and_aspect(width):
    image = Image.new("RGBA", (515, 290), (0, 0, 0, 0))
    ImageDraw.Draw(image).line(((70, 47), (212, 193)), fill=(10, 10, 10, 255), width=width)
    result = CharacterPreprocessorV4(adjust_stroke=True).preprocess(image)
    assert result["tensor"].shape == (1, 1, 28, 28)
    assert result["tensor"].max() > .5
    x, y, w, h = cv2.boundingRect(result["normalized"])
    assert abs(w - h) <= 2 and x > 0 and y > 0
    assert np.allclose(result["tensor"].numpy()[0, 0], result["normalized"] / 255)


def test_blank_fully_transparent_image_is_rejected():
    with pytest.raises(ValueError, match="Blank"):
        CharacterPreprocessorV4().preprocess(Image.new("RGBA", (120, 120), (0, 0, 0, 0)))


def test_sample_sets_keep_upper_and_lowercase_separate(tmp_path, monkeypatch):
    monkeypatch.setenv("INKSENSE_SAMPLE_DIR", str(tmp_path))
    with TestClient(app) as client:
        def capture(label, split):
            return client.post("/api/samples", files={"file": ("sample.png", png(draw_h()))},
                               data={"label": label, "split": split})
        assert capture("A", "development").status_code == 201
        assert capture("a", "development").status_code == 201
        assert capture("A", "heldout").status_code == 201
        assert capture("!", "development").status_code == 422
        assert capture("A", "test").status_code == 422
        assert client.get("/api/samples").json() == {"development": 2, "heldout": 1}
        assert len(list(Path(tmp_path).glob("*/*/*.png"))) == 3
        assert (tmp_path / "development/u0041").is_dir()
        assert (tmp_path / "development/u0061").is_dir()


def test_production_baseline_choice_and_normalized_preview():
    with TestClient(app) as client:
        for profile, expected in [("production", "v4"), ("baseline", "baseline")]:
            response = client.post("/api/predict", files={"file": ("sample.png", png(draw_h()))},
                                   data={"profile": profile, "diagnostics": "false"})
            assert response.status_code == 200, response.text
            result = response.json()
            assert result["profile"] == profile
            assert result["input_profile"] == expected
            assert result["normalized_input"].startswith("data:image/png;base64,")

