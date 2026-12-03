"""Conservative paper-frame and ruling cleanup for uploaded characters."""
from dataclasses import dataclass

import cv2
import numpy as np

SCAN_OPTIONS = ("auto", "frame", "off")
ANALYSIS_LIMIT = 768


@dataclass
class ScanCleanup:
    image: np.ndarray
    # In source pixel coordinates, in the order left, top, right, bottom.
    trim: tuple[int, int, int, int] = (0, 0, 0, 0)
    lines: tuple[int, int] = (0, 0)

    @property
    def changed(self):
        return any(self.trim) or any(self.lines)


def _gray(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image


def _reduced(gray):
    height, width = gray.shape
    scale = min(1, ANALYSIS_LIMIT / max(width, height))
    if scale == 1:
        return gray
    return cv2.resize(gray, (max(1, round(width * scale)), max(1, round(height * scale))),
                      interpolation=cv2.INTER_AREA)


def _ink_strength(gray):
    """Infer polarity on the interior rather than along a possible frame."""
    height, width = gray.shape
    y, x = max(1, height // 10), max(1, width // 10)
    interior = gray[y:height-y, x:width-x]
    paper = float(np.median(interior))
    dark, bright = np.percentile(interior, (.8, 99.2))
    # A rare speck must not choose the polarity. Fall back to the paper level
    # when a faint mark provides too little evidence for the percentile test.
    dark_distance, light_distance = paper - dark, bright - paper
    dark_ink = paper >= 128 if max(dark_distance, light_distance) < 12 else dark_distance >= light_distance
    strength = paper - gray.astype(np.float32) if dark_ink else gray.astype(np.float32) - paper
    return strength, max(dark_distance, light_distance)


def _bands(active):
    padded = np.pad(np.asarray(active, dtype=np.int8), (1, 1))
    breaks = np.flatnonzero(np.diff(padded))
    return list(zip(breaks[::2], breaks[1::2]))


def _spanning_rows(mask, coverage):
    """Require ink in both end zones as well as nearly across the row."""
    width = mask.shape[1]
    edge = max(2, round(width * .08))
    return ((mask.mean(axis=1) >= coverage) &
            (mask[:, :edge].mean(axis=1) >= .35) &
            (mask[:, -edge:].mean(axis=1) >= .35))


def _edge_cuts(mask, axis_length):
    active = _spanning_rows(mask, .88)
    n = len(active)
    reach = max(2, round(n * .04))
    max_depth = max(3, round(n * .11))
    scale = axis_length / n

    def cut(side):
        for start, stop in _bands(side):
            if start > reach:
                break
            if stop <= max_depth:
                # The extra source pixel drops aliased edges at JPEG borders.
                return min(axis_length // 7, int(np.ceil(stop * scale)) + 1)
        return 0

    return cut(active), cut(active[::-1])


def _ruling_bands(strength, contrast):
    """Select near-page-width thin rules only when separate glyph ink remains."""
    height, width = strength.shape
    if min(height, width) < 48:
        return []
    # Light ruled lines may be visible even if much fainter than the glyph.
    weak_ink = strength >= max(12., min(24., contrast * .16))
    bands = [(int(a), int(b)) for a, b in _bands(_spanning_rows(weak_ink, .89))
             if 0 < b-a <= max(2, round(height * .042)) and 0 < a and b < height]
    if not bands:
        return []
    off_rules = weak_ink.copy()
    for a, b in bands:
        off_rules[a:b] = False
    if np.count_nonzero(off_rules) < max(8, round(height * width * .001)):
        # Rule-only paper is handled below without inventing a stroke from it.
        return bands if len(bands) >= 2 else []
    _, _, glyph_width, glyph_height = cv2.boundingRect(off_rules.astype(np.uint8))
    if glyph_width > width * .81 or glyph_height < max(4, height * .055):
        # A tightly cropped glyph may itself have page-width strokes.
        return []
    return bands


def _interpolate_rules(array, strength, bands):
    reduced_height = strength.shape[0]
    original_height = array.shape[0]
    if not bands:
        return array
    result = array.copy()
    for low, high in bands:
        a = max(1, int(np.floor(low * original_height / reduced_height)))
        b = min(original_height - 1, int(np.ceil(high * original_height / reduced_height)))
        if b <= a:
            continue
        before, after = result[a-1].astype(np.float32), result[b].astype(np.float32)
        rule = strength[low:high]
        stronger = np.uint8(rule > np.median(rule) + 22)
        stronger = cv2.resize(stronger, (array.shape[1], b-a), interpolation=cv2.INTER_NEAREST)
        for row in range(a, b):
            portion = (row-a+1) / (b-a+1)
            # Blend neighbouring pixels *per column* to preserve vertical or
            # diagonal glyph strokes where they cross a rule.
            replace = stronger[row-a] == 0
            result[row, replace] = np.rint(before[replace] * (1-portion) + after[replace] * portion)
    return result


def clean_scan(image, option="auto"):
    if option not in SCAN_OPTIONS:
        raise ValueError("Unknown scan cleanup setting")
    rgb = np.asarray(image)
    h, w = rgb.shape[:2]
    if option == "off" or min(h, w) < 48:
        return ScanCleanup(rgb)
    strength, distance = _ink_strength(_reduced(_gray(rgb)))
    dark = strength >= max(22., min(42., distance * .30))
    top, bottom = _edge_cuts(dark, h)
    left, right = _edge_cuts(dark.T, w)
    cuts = [top, bottom, left, right]
    if sum(bool(value) for value in cuts) == 1:
        # A solitary wide edge stroke connected to the mark may be handwriting.
        # Leave it intact unless a paper-colored gap separates it from the mark.
        index = next(i for i, value in enumerate(cuts) if value)
        axis = dark if index < 2 else dark.T
        if index % 2:
            axis = axis[::-1]
        span = _spanning_rows(axis, .88)
        reach, depth = max(2, round(len(axis) * .04)), max(3, round(len(axis) * .11))
        end = next(stop for start, stop in _bands(span) if start <= reach and stop <= depth)
        margin = axis.shape[1] // 10
        middle = axis[end:end+2, margin:-margin]
        if middle.size and np.any(middle):
            cuts[index] = 0
    top, bottom, left, right = cuts
    cleaned = rgb[top:h-bottom, left:w-right]
    horizontal = vertical = []
    if option == "auto":
        if any(cuts):
            strength, distance = _ink_strength(_reduced(_gray(cleaned)))
        horizontal = _ruling_bands(strength, distance)
        if horizontal:
            cleaned = _interpolate_rules(cleaned, strength, horizontal)
            strength, distance = _ink_strength(_reduced(_gray(cleaned)))
        vertical = _ruling_bands(strength.T, distance)
        if vertical:
            cleaned = _interpolate_rules(cleaned.swapaxes(0, 1), strength.T, vertical).swapaxes(0, 1)
    return ScanCleanup(cleaned, (left, top, right, bottom), (len(horizontal), len(vertical)))

