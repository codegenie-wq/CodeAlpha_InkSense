import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from ml.models.cnn import InkSenseCNN
from ml.preprocessing.character import CharacterPreprocessor
from ml.preprocessing.character_v4 import CharacterPreprocessorV4
from ml.preprocessing.scan import clean_scan
from ml.recognition.v5 import BASE_VIEW_AFFINES, average_views, fuse_digits, views_for

ROOT = Path(__file__).resolve().parents[2]
V5_ARTIFACTS = ROOT / "artifacts/emnist_v5"
MODES = {"all": range(62), "digits": range(10), "uppercase": range(10, 36),
         "lowercase": range(36, 62), "letters": range(10, 62)}


class RecognitionEngine:
    def __init__(self):
        self.device = torch.device("cpu")
        self.processors = {
            "baseline": CharacterPreprocessor(),
            "v4": CharacterPreprocessorV4(),
            "v4_stroke": CharacterPreprocessorV4(adjust_stroke=True),
        }
        mapping = json.loads((ROOT / "artifacts/emnist_v3/class_mapping.json").read_text(encoding="utf-8"))
        self.character_classes = mapping
        self.symbols = [mapping[str(i)] for i in range(62)]
        self.models = {"digits": self.load_model("mnist_v1", 10), "characters": self.load_model("emnist_v3", 62)}
        self.release = {"production": "v4", "variant": "standard", "fusion": False, "temperatures": {}}
        config = V5_ARTIFACTS / "deployment.json"
        if config.is_file() and (V5_ARTIFACTS / "best_model.pth").is_file():
            self.release = json.loads(config.read_text(encoding="utf-8"))
            self.models["v5"] = self.load_model("emnist_v5", 62)

    def load_model(self, folder, classes):
        model = InkSenseCNN(num_classes=classes)
        model.load_state_dict(torch.load(ROOT / "artifacts" / folder / "best_model.pth",
                                         map_location=self.device, weights_only=True))
        return model.eval()

    def predict(self, image, mode="all", profile="production", *, scan_cleanup=None):
        start = time.perf_counter()
        if mode not in MODES:
            raise ValueError("Invalid recognition mode")
        if isinstance(image, Image.Image):
            alpha = image.convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", alpha.size, "white"), alpha).convert("RGB")

        scan = clean_scan(image, scan_cleanup) if scan_cleanup in {"auto", "frame"} else None
        source = image
        if scan is not None and scan.changed:
            image = np.ascontiguousarray(scan.image)

        requested = profile
        if profile in {"production", "v4_production", "v5_candidate"}:
            profile = "v4_stroke" if scan is not None and scan.changed else self.input_profile(image)
        if profile.removesuffix("_tta") not in self.processors:
            raise ValueError("Unknown recognition profile")
        processed = self.processors[profile.removesuffix("_tta")].preprocess(image)
        tensor = processed["tensor"]
        use_v5 = mode != "digits" and (
            requested == "v5_candidate" or (requested == "production" and self.release["production"] == "v5"))
        if use_v5 and "v5" not in self.models:
            raise ValueError("The V5 comparison checkpoint is unavailable")

        key = "digits" if mode == "digits" else "v5" if use_v5 else "characters"
        classes = list("0123456789") if key == "digits" else self.symbols
        indices = list(MODES[mode])
        variant = self.release["variant"] if use_v5 else "standard"
        fusion = bool(use_v5 and mode == "all" and self.release["fusion"])
        explanation = {"key": key, "variant": variant, "fusion": fusion}
        if use_v5:
            views = views_for(tensor, variant)
            processed["tensor"] = views[:1]
            processed["normalized"] = (views[0, 0].numpy() * 255).round().astype(np.uint8)
        else:
            views = self.legacy_views(tensor, profile)
        processed["model_views"] = views
        temperature = self.release["temperatures"].get("emnist", 1.) if use_v5 else 1.
        with torch.inference_mode():
            per_view = (self.models[key](views) / temperature).softmax(dim=1)
            probabilities = average_views(per_view) if use_v5 else (
                .4 * per_view[0] + .6 * per_view[1:].mean(0) if len(views) > 1 else per_view[0])
            if fusion:
                digit_scores = (self.models["digits"](views[:1])[0] / self.release["temperatures"]["mnist"]).softmax(0)
                probabilities = fuse_digits(probabilities, digit_scores)
                fusion = bool(average_views(per_view)[:10].sum() >= .48)
                explanation["fusion"] = fusion
            restricted = probabilities[indices]
            values, positions = restricted.topk(min(5, len(indices)))
            votes = int((per_view[:, indices].argmax(1) == positions[0]).sum())
            mode_probability = float(restricted.sum())
        predictions = [{"character": classes[indices[position]], "confidence": float(value)}
                       for value, position in zip(values.tolist(), positions.tolist())]
        best = predictions[0]
        confidence = best["confidence"]
        margin = confidence - predictions[1]["confidence"]
        x, y, width, height = processed["bounding_box"]
        image_height, image_width = processed["grayscale"].shape
        touches_edge = x == 0 or y == 0 or x + width == image_width or y + height == image_height
        if scan is not None and scan.changed:
            left, top, _, _ = scan.trim
            processed["bounding_box"] = (x + left, y + top, width, height)
            processed["cleaned"] = processed["grayscale"]
            source_pixels = np.asarray(source)
            processed["grayscale"] = (cv2.cvtColor(source_pixels, cv2.COLOR_RGB2GRAY)
                                      if source_pixels.ndim == 3 else source_pixels)
        if confidence < .40 or mode_probability < .5 or (len(views) > 1 and votes < len(views) / 2):
            status = "uncertain"
        elif confidence < .75 or margin < .15 or touches_edge or votes < len(views):
            status = "review"
        else:
            status = "confident"
        model = {"digits": "MNIST CNN V1", "characters": "EMNIST CNN V3", "v5": "EMNIST CNN V5"}[key]
        if fusion:
            model += " + MNIST V1"
        return {"prediction": best["character"], "confidence": confidence, "alternatives": predictions,
                "margin": margin, "status": status, "mode": mode, "mode_probability": mode_probability,
                "model": model, "latency_ms": (time.perf_counter()-start)*1000, "profile": requested,
                "input_profile": profile, "view_profile": variant, "foreground_touches_edge": touches_edge,
                "view_agreement": {"matching": votes, "total": len(views)}, "explanation": explanation,
                "preprocessing": processed,
                **({"scan_cleanup": {"option": scan_cleanup,
                                     "trim": scan.trim if scan else (0, 0, 0, 0),
                                     "horizontal_lines": scan.lines[0] if scan else 0,
                                     "vertical_lines": scan.lines[1] if scan else 0}}
                   if scan_cleanup is not None else {})}

    @staticmethod
    def legacy_views(tensor, profile):
        if not profile.endswith("_tta"):
            return tensor
        pixels = tensor[0, 0].numpy()
        views = [pixels]
        for angle, scale, dx, dy in ((-7, 1, 1, 0), (7, 1, -1, 0), (0, .93, 0, -1), (0, 1.06, 0, 1)):
            matrix = cv2.getRotationMatrix2D((13.5, 13.5), angle, scale)
            matrix[:, 2] += (dx, dy)
            views.append(cv2.warpAffine(pixels, matrix, (28, 28)))
        return torch.from_numpy(np.stack(views))[:, None]

    @staticmethod
    def input_profile(image):
        pixels = np.asarray(image)
        gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY) if pixels.ndim == 3 else pixels
        if gray.ndim != 2 or min(gray.shape) < 3:
            return "baseline"
        border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
        low, middle, high = np.percentile(border, (10, 50, 90))
        obvious_light_ink = float(gray.max()) - middle > middle - float(gray.min()) + 12
        obvious_dark_ink = middle - float(gray.min()) > float(gray.max()) - middle + 12
        uneven = high - low > 20
        polarity_conflict = (middle < 128 and obvious_dark_ink) or (middle >= 128 and obvious_light_ink)
        return "v4" if uneven or polarity_conflict else "baseline"

    @staticmethod
    def activation_logits(model, tensor):
        activations = model.features[:7](tensor)
        return activations, model.classifier(model.features[7:](activations))

    @staticmethod
    def activation_maps(score, activations):
        gradients = torch.autograd.grad(score, activations)
        maps = []
        for activation, gradient in zip(activations, gradients):
            weights = gradient.mean(dim=(2, 3), keepdim=True)
            values = (weights * activation).sum(dim=1).detach().cpu().numpy()
            maps.append([cv2.resize(value, (28, 28)) for value in values])
        return maps

    def explain(self, tensor, mode="all", character=None):
        key = "digits" if mode == "digits" else "characters"
        activation, logits = self.activation_logits(self.models[key], tensor)
        classes = list("0123456789") if key == "digits" else self.symbols
        target = int(logits[0].argmax()) if character is None else classes.index(character)
        return self.normalize_cam(self.activation_maps(logits[0, target], (activation,))[0][0])

    def explain_prediction(self, processed, result):
        info = result["explanation"]
        key = info["key"]
        if key != "v5":
            return self.explain(processed["tensor"], result["mode"], result["prediction"])
        views = processed["model_views"]
        activations, logits = self.activation_logits(self.models[key], views)
        source = [activations]
        probabilities = average_views((logits / self.release["temperatures"]["emnist"]).softmax(dim=1))
        if info["fusion"] and self.symbols.index(result["prediction"]) < 10:
            specialist, digits = self.activation_logits(self.models["digits"], views[:1])
            probabilities = fuse_digits(probabilities, (digits[0] / self.release["temperatures"]["mnist"]).softmax(0))
            source.append(specialist)
        maps = self.activation_maps(probabilities[self.symbols.index(result["prediction"])], tuple(source))
        cam = maps[0][0]
        if len(views) > 1:
            for matrix, anomaly in zip(BASE_VIEW_AFFINES, maps[0][1:]):
                cam += cv2.warpAffine(anomaly, cv2.invertAffineTransform(matrix), (28, 28))
        if len(maps) > 1:
            cam += maps[1][0]
        return self.normalize_cam(cam)

    @staticmethod
    def normalize_cam(cam):
        cam = np.maximum(cam, 0)
        peak = cam.max()
        return cam / peak if peak else cam

