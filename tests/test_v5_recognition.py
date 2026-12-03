import io

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.main import app
from ml.recognition.engine import RecognitionEngine, V5_ARTIFACTS
from ml.recognition.v5 import augment_batch, fuse_digits


def test_fusion_preserves_category_probability_and_leaves_non_digit_gate_unchanged():
    normal = torch.zeros(2, 62)
    normal[0, 4], normal[0, 50] = .31, .69
    normal[1, 4], normal[1, 0], normal[1, 50] = .37, .20, .43
    specialist = torch.zeros(2, 10)
    specialist[:, 4] = 1.
    fused = fuse_digits(normal, specialist)
    assert torch.equal(fused[0], normal[0])
    torch.testing.assert_close(fused[:, :10].sum(1), normal[:, :10].sum(1))
    assert torch.equal(fused[:, 10:], normal[:, 10:])
    assert fused[1].argmax().item() == 4


def test_batch_augmentation_is_seeded_bounded_and_retains_ink():
    img = torch.zeros(8, 1, 28, 28)
    img[:, 0, 5:8, 13:16] = 1.
    img[:, 0, 12:23, 13:16] = 1.
    first = augment_batch(img, torch.Generator().manual_seed(7), 1.)
    second = augment_batch(img, torch.Generator().manual_seed(7), 1.)
    assert torch.equal(first, second)
    assert first.min() >= 0 and first.max() <= 1
    assert torch.all(first.flatten(1).sum(1) >= img.flatten(1).sum(1) * .35)


@pytest.mark.skipif(not (V5_ARTIFACTS / "best_model.pth").exists(), reason="V5 experiment assets are not installed")
def test_v5_route_stamps_and_explains_the_actual_model(monkeypatch):
    used = []
    original = RecognitionEngine.activation_logits

    def record(model, tensor):
        used.append(model)
        return original(model, tensor)

    monkeypatch.setattr(RecognitionEngine, "activation_logits", staticmethod(record))
    image = Image.new("L", (128, 110), "white")
    draw = ImageDraw.Draw(image)
    draw.line([(74, 19), (36, 67), (91, 65)], fill=0, width=8)
    draw.line([(70, 36), (70, 91)], fill=0, width=8)
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    file = {"file": ("four.png", buffer.getvalue(), "image/png")}
    with TestClient(app) as client:
        v5 = client.post("/api/predict", files=file, data={"profile": "v5_candidate"})
        assert v5.status_code == 200, v5.text
        assert v5.json()["model"].startswith("EMNIST CNN V5")
        assert v5.json()["heatmap"].startswith("data:image/png;base64,")
        assert used[0] is app.state.engine.models["v5"]
        legacy = client.post("/api/predict", files=file, data={"profile": "v4_production"})
        assert legacy.json()["model"] == "EMNIST CNN V3"
        assert used[-1] is app.state.engine.models["characters"]
        assert client.get("/api/analytics/emnist_v5").json()["metrics"]["samples"] == 116323
        assert "explanation" not in v5.json()
        scores = np.array([item["confidence"] for item in v5.json()["alternatives"]])
        assert np.all(np.diff(scores) <= 0) and scores.sum() <= 1.00001

