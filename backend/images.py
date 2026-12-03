import base64
import io

import cv2
import numpy as np
from fastapi import HTTPException
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_UPLOAD = 10 * 1024 * 1024
FORMATS = {"PNG", "JPEG", "WEBP", "BMP"}


def load_image(file):
    raw = file.file.read(MAX_UPLOAD + 1)
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, "Maximum file size is 10 MiB.")
    try:
        with Image.open(io.BytesIO(raw)) as image:
            if image.format not in FORMATS or getattr(image, "is_animated", False):
                raise HTTPException(415, "Use a static PNG, JPEG, WebP or BMP image.")
            if image.width * image.height > 16_000_000 or max(image.size) > 8192:
                raise HTTPException(413, "Images must fit within 16 megapixels and 8192 pixels per side.")
            if min(image.size) < 3:
                raise HTTPException(422, "The image needs at least 3 pixels on each side.")
            return ImageOps.exif_transpose(image).convert("RGBA")
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise HTTPException(413, "Image dimensions are too large.") from None
    except (OSError, SyntaxError, ValueError, UnidentifiedImageError):
        raise HTTPException(400, "The upload could not be decoded as an image.") from None


def flatten(image):
    return Image.alpha_composite(Image.new("RGBA", image.size, "white"), image).convert("RGB")


def encode(image, format="PNG", limit=None):
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)
    if limit:
        image = image.copy()
        image.thumbnail((limit, limit), Image.Resampling.LANCZOS)
    with io.BytesIO() as buffer:
        image.save(buffer, format, quality=85)
        return f"data:image/{format.lower()};base64," + base64.b64encode(buffer.getvalue()).decode()


def line_regions(image):
    """Find horizontal ink bands in a clean, upright, single-column page."""
    gray = np.asarray(ImageOps.grayscale(image))
    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    if int(gray.max()) - int(gray.min()) < 20:
        return []
    if np.median(border) < 128:
        gray = 255 - gray
    mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    height, width = mask.shape
    row_counts = np.count_nonzero(mask, axis=1)
    active = (row_counts >= max(2, round(width * .002))).astype(np.uint8)
    gap = max(3, min(11, round(height * .003))) | 1
    active = cv2.morphologyEx(active[:, None], cv2.MORPH_CLOSE,
                             np.ones((gap, 1), np.uint8)).ravel()
    edges = np.flatnonzero(np.diff(np.r_[0, active, 0].astype(int)))
    bands = [(int(y1), int(y2)) for y1, y2 in zip(edges[::2], edges[1::2])
             if y2 - y1 >= 4 and np.count_nonzero(mask[y1:y2]) >= 15]
    result = []
    for index, (top, bottom) in enumerate(bands):
        previous = (bands[index - 1][1] + top) // 2 if index else 0
        following = (bands[index + 1][0] + bottom) // 2 if index + 1 < len(bands) else height
        pad = max(4, round((bottom - top) * .18))
        left, _, box_width, _ = cv2.boundingRect(mask[top:bottom])
        result.append([max(0, left - pad), max(previous, top - pad),
                       min(width, left + box_width + pad), min(following, bottom + pad)])
    return result

