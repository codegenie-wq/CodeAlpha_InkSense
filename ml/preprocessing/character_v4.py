"""Convert upright application inputs to the dimensions used in CNN training."""
import cv2
import numpy as np
import torch
from PIL import Image


class CharacterPreprocessorV4:
    def __init__(self, adjust_stroke=False):
        self.adjust_stroke = adjust_stroke

    def preprocess(self, image):
        if isinstance(image, Image.Image):
            rgba = image.convert("RGBA")
            image = np.asarray(Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB"))
        image = np.asarray(image)
        if image.ndim == 3 and image.shape[2] == 4:
            alpha = image[..., 3:4].astype(np.float32) / 255
            image = np.rint(image[..., :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
        if gray.ndim != 2 or not gray.size or min(gray.shape) < 3:
            raise ValueError("Image is too small")
        gray = np.asarray(gray, dtype=np.uint8)
        height, width = gray.shape
        border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
        median = float(np.median(border))
        low, high = float(gray.min()), float(gray.max())
        # Use distance from the *observed* border color, including mid-gray paper.
        dark_ink = median - low >= high - median
        signal = gray if dark_ink else 255 - gray
        border_signal = border if dark_ink else 255 - border
        background = float(np.median(border_signal))
        ink = np.clip(background - signal.astype(np.float32), 0, 255)
        # Smooth uneven illumination only when the border indicates it.
        if np.percentile(border_signal, 90) - np.percentile(border_signal, 10) > 20:
            reduced = cv2.resize(signal, (max(3, round(width * min(1, 180 / max(width, height)))),
                                          max(3, round(height * min(1, 180 / max(width, height))))),
                                 interpolation=cv2.INTER_AREA)
            size = max(5, round(min(reduced.shape) / 4)) | 1
            paper = cv2.morphologyEx(reduced, cv2.MORPH_CLOSE,
                                     cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
            paper = cv2.resize(paper, (width, height), interpolation=cv2.INTER_LINEAR)
            ink = np.maximum(paper.astype(np.float32) - signal, 0)
        if ink.max() < 18:
            raise ValueError("Blank or low-contrast image")
        inverted = np.uint8(ink)
        threshold = cv2.threshold(inverted, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[0]
        seed = np.uint8(inverted >= max(12, threshold)) * 255
        count, labels, stats, _ = cv2.connectedComponentsWithStats(seed)
        if count <= 1:
            raise ValueError("No handwriting detected")
        areas = stats[1:, cv2.CC_STAT_AREA]
        anchor = int(areas.argmax()) + 1
        largest = int(areas.max())
        if largest < 5:
            raise ValueError("Insufficient handwriting")
        ax, ay, aw, ah, _ = stats[anchor]
        span = max(aw, ah)
        keep = np.zeros(count, dtype=bool)
        for index, (x, y, w, h, area) in enumerate(stats[1:], 1):
            gap_x = max(0, ax - x - w, x - ax - aw)
            gap_y = max(0, ay - y - h, y - ay - ah)
            keep[index] = index == anchor or (
                area >= max(2, largest * .009) and
                gap_x <= span * .52 and gap_y <= span * .62
            )
        mask = np.uint8(keep[labels]) * 255
        x, y, w, h = cv2.boundingRect(mask)
        if cv2.countNonZero(mask) > width * height * .94:
            raise ValueError("No isolated handwriting detected")
        # Retain anti-aliased edge intensities contiguous with the accepted ink.
        pad = max(1, min(5, round(max(w, h) * .012)))
        left, top, right, bottom = max(0, x-pad), max(0, y-pad), min(width, x+w+pad), min(height, y+h+pad)
        region = mask[top:bottom, left:right]
        neighborhood = cv2.dilate(region, np.ones((pad * 2 + 1, pad * 2 + 1), np.uint8))
        pixels = ink[top:bottom, left:right]
        peak = max(24, float(np.percentile(pixels[region > 0], 90)))
        crop = np.uint8(np.clip(pixels * (255 / peak), 0, 255)) * (neighborhood > 0)
        scale = 21 / max(w, h)
        new_width, new_height = max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale))
        scaled = cv2.resize(crop, (new_width, new_height),
                            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        canvas = np.zeros((28, 28), dtype=np.uint8)
        ox, oy = (28-new_width)//2, (28-new_height)//2
        canvas[oy:oy+new_height, ox:ox+new_width] = scaled
        stroke_action = "unchanged"
        if self.adjust_stroke:
            active = np.uint8(canvas > 75)
            distances = cv2.distanceTransform(active, cv2.DIST_L2, 3)
            radius = float(np.percentile(distances[active > 0], 85)) if active.any() else 0
            kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
            if 0 < radius < 1.15:
                canvas = cv2.addWeighted(canvas, .45, cv2.dilate(canvas, kernel), .55, 0)
                stroke_action = "thickened"
            elif radius > 2.85:
                canvas = cv2.addWeighted(canvas, .52, cv2.erode(canvas, kernel), .48, 0)
                stroke_action = "thinned"
        moments = cv2.moments(canvas)
        if not moments["m00"]:
            raise ValueError("Insufficient handwriting")
        cx, cy = moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]
        left_ink, top_ink, wi, hi = cv2.boundingRect(canvas)
        # Keep a margin while limiting center-of-mass movement on asymmetric glyphs.
        dx = float(np.clip(13.5-cx, max(-3, 1-left_ink), min(3, 27-left_ink-wi)))
        dy = float(np.clip(13.5-cy, max(-3, 1-top_ink), min(3, 27-top_ink-hi)))
        canvas = cv2.warpAffine(canvas, np.float32([[1, 0, dx], [0, 1, dy]]), (28, 28))
        peak = int(canvas.max())
        if 0 < peak < 150:
            # Recover contrast lost when anti-aliasing very narrow confirmed strokes.
            canvas = np.uint8(np.clip(canvas.astype(np.float32) * min(1.6, 150 / peak), 0, 255))
        return {
            "tensor": torch.from_numpy(canvas.astype(np.float32) / 255)[None, None],
            "original": image, "grayscale": gray, "inverted": inverted, "binary": mask,
            "cropped": crop, "normalized": canvas, "bounding_box": [x, y, w, h],
            "threshold": float(threshold), "foreground_ratio": cv2.countNonZero(mask) / mask.size,
            "stroke_adjustment": stroke_action,
        }

