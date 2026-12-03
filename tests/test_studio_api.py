import io
import os
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from backend.main import app
from ml.models.cnn import InkSenseCNN


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    db = tmp_path_factory.mktemp("history") / "test.sqlite3"
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("INKSENSE_HISTORY_DB", str(db))
        with TestClient(app) as test_client:
            yield test_client


def png(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def character():
    image = Image.new("RGBA", (140, 160), (0, 0, 0, 0))
    ImageDraw.Draw(image).line([(35, 40), (70, 18), (70, 134)], width=13, fill=(0, 0, 0, 255))
    return png(image)


def upload(client, route, image, **form):
    return client.post(route, files={"file": ("test.png", image, "image/png")}, data=form)


def test_health_and_checkpoint_loading(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["models"][:2] == ["MNIST V1", "EMNIST V3"]
    assert response.json()["ocr"] == "lazy"
    assert isinstance(app.state.engine.models["digits"], InkSenseCNN)
    assert not app.state.engine.models["characters"].training


def test_preprocessing_transparency_and_grad_cam(client, character):
    response = upload(client, "/api/predict", character, mode="digits")
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["prediction"].isdigit()
    assert data["bounding_box"][2] > 0
    assert data["dimensions"] == [140, 160]
    assert 0 < data["foreground_ratio"] < .4
    assert set(data["preprocessing"]) == {"grayscale", "inverted", "binary", "cropped", "normalized"}
    for key in ("heatmap", "overlay"):
        import base64

        pixels = base64.b64decode(data[key].split(",")[1])
        with Image.open(io.BytesIO(pixels)) as explained:
            assert explained.size == (28, 28)
            assert np.asarray(explained).std() > 0
    assert len(data["alternatives"]) == 5
    assert data["confidence"] == data["alternatives"][0]["confidence"]
    assert data["latency_ms"] >= 0
    assert data["history_id"] is None


@pytest.mark.parametrize(("mode", "allowed", "model"), [
    ("all", "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz", "EMNIST CNN V3"),
    ("digits", "0123456789", "MNIST CNN V1"),
    ("uppercase", "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "EMNIST CNN V3"),
    ("lowercase", "abcdefghijklmnopqrstuvwxyz", "EMNIST CNN V3"),
    ("letters", "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz", "EMNIST CNN V3"),
])
def test_modes(client, character, mode, allowed, model):
    response = upload(client, "/api/predict", character, mode=mode, diagnostics="false")
    assert response.status_code == 200
    data = response.json()
    if mode != "digits" and app.state.engine.release["production"] == "v5":
        model = "EMNIST CNN V5"
        if mode == "all" and data["model"].endswith(" + MNIST V1"):
            assert app.state.engine.release["fusion"]
            model += " + MNIST V1"
    assert data["model"] == model
    assert data["prediction"] in allowed
    assert all(result["character"] in allowed for result in data["alternatives"])
    assert 0 <= data["mode_probability"] <= 1.000001


def test_blank_image(client):
    response = upload(client, "/api/predict", png(Image.new("RGB", (40, 40), "white")))
    assert response.status_code == 422
    assert "Blank" in response.json()["detail"]


def test_invalid_and_disallowed_image(client):
    assert upload(client, "/api/predict", b"not an image").status_code == 400
    buffer = io.BytesIO()
    Image.new("RGB", (20, 20)).save(buffer, "GIF")
    assert upload(client, "/api/predict", buffer.getvalue()).status_code == 415


def test_mode_and_upload_limits(client, character):
    assert upload(client, "/api/predict", character, mode="invalid").status_code == 422
    assert upload(client, "/api/predict", b"0" * (10 * 1024 * 1024 + 1)).status_code == 413
    assert upload(client, "/api/predict", png(Image.new("L", (8193, 3)))).status_code == 413


def test_batch_partial_failure(client, character):
    response = client.post("/api/batch", files=[
        ("files", ("first.png", character)), ("files", ("bad.png", b"bad")),
        ("files", ("last.png", character)),
    ], data={"mode": "digits"})
    assert response.status_code == 200
    first, middle, last = response.json()["items"]
    assert first["result"]["model"] == last["result"]["model"] == "MNIST CNN V1"
    assert middle["error"] and "result" not in middle


def test_history_persistence_filter_and_exports(client, character):
    result = upload(client, "/api/predict", character, mode="digits", kind="character", save="true").json()
    entry_id = result["history_id"]
    assert entry_id
    assert client.get("/api/history/summary").json()["character"] >= 1
    response = client.get("/api/history", params={"q": "MNIST", "kind": "character", "sort": "oldest"})
    assert entry_id in [entry["id"] for entry in response.json()["items"]]
    detail = client.get(f"/api/history/{entry_id}").json()
    assert detail["result"]["prediction"] == result["prediction"]
    assert detail["thumbnail"].startswith("data:image/webp;base64,")
    assert client.get("/api/history/export/csv").content.startswith(b"\xef\xbb\xbfid,timestamp")
    assert client.get("/api/history/export/json").json()[0]["id"] == entry_id
    assert client.delete("/api/history?confirm=false").status_code == 422
    assert client.delete(f"/api/history/{entry_id}").json()["deleted"] == 1
    assert client.get(f"/api/history/{entry_id}").status_code == 404
    assert client.delete("/api/history?confirm=true").status_code == 200


def test_history_retention_preference(client, character):
    assert client.put("/api/settings/history", json={"retention": 0}).status_code == 200
    try:
        assert client.get("/api/settings/history").json() == {"retention": 0}
        result = upload(client, "/api/predict", character, save="true").json()
        assert result["history_id"] is None
    finally:
        client.put("/api/settings/history", json={"retention": -1})


def test_pdf_export(client):
    response = client.post("/api/exports/pdf", json={"text": "First & second <line>\nThird line"})
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.content.startswith(b"%PDF")


def test_segment_reading_order_and_validation(client):
    image = Image.new("RGB", (420, 160), "white")
    drawer = ImageDraw.Draw(image)
    drawer.rectangle((22, 19, 130, 29), fill="black")
    drawer.rectangle((17, 102, 220, 116), fill="black")
    response = upload(client, "/api/text/segments", png(image))
    assert response.status_code == 200
    boxes = response.json()["boxes"]
    assert len(boxes) == 2
    assert boxes[0][3] < boxes[1][1]
    for box, mark in zip(boxes, ([22, 19, 130, 29], [17, 102, 220, 116])):
        assert box[0] <= mark[0] < mark[2] <= box[2]
        assert box[1] <= mark[1] < mark[3] <= box[3]
    assert response.json()["cleaned_preview"].startswith("data:image/webp;base64,")
    assert upload(client, "/api/text", png(image), layout="page", regions="[[0,0,9999,9999]]").status_code == 422


def test_experiment_and_dataset_endpoints(client):
    models = client.get("/api/models").json()["classifiers"]
    assert [model["split"] for model in models[:3]] == ["Independent test", "Validation", "Independent test"]
    result = client.get("/api/analytics/emnist_v3").json()
    assert result["metrics"]["samples"] == 116323
    assert len(result["class_report"]) == len(result["confusion"]) == 62
    assert sum(sum(row) for row in result["confusion"]) == 116323
    assert result["parameters"] == sum(p.numel() for p in app.state.engine.models["characters"].parameters())
    dataset = client.get("/api/datasets/emnist").json()
    assert len(dataset["characters"]) == len(dataset["distribution"]) == 62
    assert sum(row["test_samples"] for row in dataset["distribution"]) == dataset["test"]
    if (Path(__file__).resolve().parents[1] / "data/EMNIST/raw/emnist-byclass-train-images-idx3-ubyte").is_file():
        assert len(dataset["samples"]) == 62


@pytest.mark.skipif(os.environ.get("INKSENSE_TEST_OCR") != "1", reason="Set INKSENSE_TEST_OCR=1 to test the cached pretrained model")
def test_actual_trocr_line_and_page_inference(client):
    font_path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/segoesc.ttf"
    if not font_path.is_file():
        pytest.skip("Segoe Script is needed for the deterministic handwritten-style fixture")
    font = ImageFont.truetype(str(font_path), 50)
    image = Image.new("RGB", (620, 190), "white")
    draw = ImageDraw.Draw(image)
    draw.text((20, 12), "The quick brown fox", font=font, fill="black")
    single = upload(client, "/api/text", png(image.crop((0, 0, 620, 95))))
    assert single.status_code == 200, single.text
    assert single.json()["text"].strip().lower().rstrip(".").strip() == "the quick brown fox"
    assert "confidence" not in single.json()
    draw.text((20, 102), "jumps over the dog", font=font, fill="black")
    response = upload(client, "/api/text", png(image), layout="page")
    assert response.status_code == 200, response.text
    assert [line.lower().strip().rstrip(".").strip() for line in response.json()["lines"]] == [
        "the quick brown fox", "jumps over the dog",
    ]
    assert client.get("/api/health").json()["ocr"] == "loaded"

