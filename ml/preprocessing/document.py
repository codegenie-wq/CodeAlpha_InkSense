"""Prepare line images for TrOCR without changing character recognition."""
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image


@dataclass
class Document:
    image: Image.Image
    mask: np.ndarray
    angle: float
    frame: tuple[int, int, int, int]
    rules: int


def bands(active):
    edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def reduced(gray, limit=1250):
    ratio = min(1, limit / max(gray.shape))
    if ratio == 1:
        return gray
    h, w = gray.shape
    return cv2.resize(gray, (max(1, round(w * ratio)), max(1, round(h * ratio))), interpolation=cv2.INTER_AREA)


def normalize(gray):
    """Estimate the paper surface on a smaller image, keeping native ink resolution."""
    small = reduced(gray, 640)
    size = max(9, round(min(small.shape) * .12)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    paper = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    paper = cv2.GaussianBlur(paper, (0, 0), max(2., size / 5))
    paper = cv2.resize(paper, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)
    ink = np.maximum(paper.astype(np.int16) - gray, 0)
    return np.uint8(np.clip(255 - 1.22 * np.maximum(ink - 5, 0), 0, 255))


def deskew(gray):
    probe = reduced(gray)
    h, w = probe.shape
    if min(h, w) < 40:
        return gray, 0.
    edges = cv2.Canny(cv2.GaussianBlur(probe, (3, 3), 0), 32, 85)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 720, max(40, w // 8), minLineLength=round(w*.48),
                            maxLineGap=max(4, round(w*.04)))
    if lines is None:
        return gray, 0.
    angles = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        angle = np.degrees(np.arctan2(float(y2-y1), float(x2-x1)))
        if abs(angle) <= 6:
            angles.append(angle)
    if len(angles) < 2:
        return gray, 0.
    angle = float(np.median(angles))
    if abs(angle) < .35 or sum(abs(a-angle) < .6 for a in angles) < len(angles)*.65:
        return gray, 0.
    h, w = gray.shape
    transform = cv2.getRotationMatrix2D(((w-1)/2, (h-1)/2), angle, 1.)
    return cv2.warpAffine(gray, transform, (w, h), flags=cv2.INTER_LINEAR, borderValue=255), angle


def horizontal_strength(gray, fraction, threshold, *, end_support=False):
    h, w = gray.shape
    dark = np.uint8(gray < threshold)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((1, max(3, round(w*.018)) | 1), np.uint8))
    supported = dark.sum(axis=1) >= w*fraction
    if end_support:
        edge = max(2, round(w*.07))
        nearby = cv2.dilate(dark, np.ones((3, 1), np.uint8))
        supported &= (nearby[:, :edge].mean(axis=1) >= .38) & (nearby[:, -edge:].mean(axis=1) >= .38)
    return supported


def frame_edges(gray):
    height, width = gray.shape
    probe = reduced(gray)
    h, w = probe.shape

    def ends(ink):
        n = len(ink)
        limit = max(2, round(n*.12))
        return next((b for a, b in bands(ink) if a < limit and b <= limit), 0)

    x = horizontal_strength(probe.T.copy(), .49, 204)
    y = horizontal_strength(probe, .49, 204)
    cuts = (ends(x), ends(y), ends(x[::-1]), ends(y[::-1]))
    # A rectangular border supplies support along two axes. Keep solitary
    # horizontal marks for the thinner and more conservative ruling detector.
    if not (cuts[0] or cuts[2]) or not (cuts[1] or cuts[3]):
        return (0, 0, 0, 0)
    return tuple(int(np.ceil(n * scale)) + 5 if n else 0
                 for n, scale in zip(cuts, (width/w, height/h, width/w, height/h)))


def remove_rules(gray):
    h, w = gray.shape
    probe = reduced(gray)
    ph, pw = probe.shape
    if min(ph, pw) < 40:
        return gray, 0
    candidates = bands(horizontal_strength(probe, .50, 237, end_support=True))
    candidates = [(a, b) for a, b in candidates if 0 < a < b < ph and b-a <= max(4, round(ph*.019))]
    if not candidates:
        return gray, 0
    cleaned = gray.copy()
    pad = max(2, round(h * .006))
    removed = 0
    for top, bottom in candidates:
        a = max(0, int(np.floor(top*h/ph)) - pad)
        b = min(h, int(np.ceil(bottom*h/ph)) + pad)
        strength = 255 - gray[a:b].astype(np.int16)
        # Rule intensity varies among rows. Retain locally darker marks,
        # including punctuation and pen strokes that cross a ruling line.
        span = np.uint8(strength.max(axis=0, keepdims=True))
        median = np.median(span)
        # Broad strokes plus paper texture can form a false band. A physical
        # rule also has comparable contrast across its unobstructed length.
        if np.percentile(span, 40) < max(34, .4*median):
            continue
        kernel = np.ones((1, max(9, round(w*.035)) | 1), np.uint8)
        filled = cv2.morphologyEx(span, cv2.MORPH_CLOSE, kernel)
        rule = cv2.morphologyEx(filled, cv2.MORPH_OPEN, kernel).astype(np.int16)
        dark_ink = strength >= np.maximum(median + 58, rule + 32)
        # Recover crossings where the ink and ruling have similar intensities.
        over = gray[max(0,a-3):a]
        under = gray[b:min(h,b+3)]
        if over.size and under.size:
            crosses = (over.min(axis=0) < 135) & (under.min(axis=0) < 135)
            dark_ink |= crosses
        cleaned[a:b] = np.where(dark_ink, gray[a:b], 255)
        removed += 1
    return cleaned, removed


def ink_mask(gray):
    threshold = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[0]
    raw = np.uint8(gray < min(227, threshold + 15))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(raw)
    minimum = max(3, round(gray.size / 240000))
    keep = stats[:, cv2.CC_STAT_AREA] >= minimum
    keep[0] = False
    return np.uint8(keep[labels])


def clear_photo_margin(gray):
    """Remove large scanner or desk wedges only when confined to a page edge."""
    probe = reduced(gray)
    h, w = probe.shape
    _, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(probe < 164))
    remove = np.zeros(len(stats), dtype=np.uint8)
    for i, (x, y, bw, bh, area) in enumerate(stats[1:], 1):
        side = (x == 0 or x+bw == w) and bw < w*.07 and bh > h*.18
        end = (y == 0 or y+bh == h) and bh < h*.07 and bw > w*.18
        if (side or end) and area > max(35, .12*bw*bh):
            remove[i] = 1
    if remove.any():
        margin = cv2.dilate(remove[labels], np.ones((5, 5), np.uint8))
        gray[cv2.resize(margin, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST) != 0] = 255


def prepare_document(image):
    gray = np.asarray(image.convert("L"))
    corrected, angle = deskew(gray)
    output = normalize(corrected)
    clear_photo_margin(output)
    h, w = output.shape
    left, top, right, bottom = frame_edges(output)
    interior = output[top:h-bottom, left:w-right]
    interior, rules = remove_rules(interior)
    output[:top] = output[h-bottom:] = 255
    output[:, :left] = output[:, w-right:] = 255
    output[top:h-bottom, left:w-right] = interior
    return Document(Image.fromarray(output), ink_mask(output), angle, (left, top, right, bottom), rules)


def document_regions(mask):
    """Find text rows after deskew and paper cleanup, then include nearby diacritics."""
    h, w = mask.shape
    counts = np.count_nonzero(mask, axis=1)
    active = (counts >= max(2, round(np.percentile(counts, 95) * .065))).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    sizes = stats[1:, cv2.CC_STAT_HEIGHT]
    areas = stats[1:, cv2.CC_STAT_AREA]
    substantial = sizes[(sizes >= 4) & (areas >= max(12, mask.size / 50000))]
    letter = float(np.percentile(substantial, 65)) if substantial.size else 8.
    gap = min(max(3, round(letter*.42)), max(3, round(h*.065))) | 1
    active = cv2.morphologyEx(active[:, None], cv2.MORPH_CLOSE, np.ones((gap, 1), np.uint8)).ravel()
    rows = [(a,b) for a,b in bands(active) if b-a >= max(3, round(letter*.32))
            and int(mask[a:b].sum()) >= max(12, int(letter*.6))]
    boxes = []
    for i, (a,b) in enumerate(rows):
        above = (rows[i-1][1] + a)//2 if i else 0
        below = (b + rows[i+1][0])//2 if i+1 < len(rows) else h
        y1, y2 = max(above, a-round(letter*.48)), min(below, b+round(letter*.48))
        region = mask[y1:y2]
        _, _, parts, _ = cv2.connectedComponentsWithStats(region)
        substantial = parts[1:, cv2.CC_STAT_HEIGHT] >= max(3, round(letter*.23))
        if substantial.any():
            spans = parts[1:][substantial]
            left = spans[:, cv2.CC_STAT_LEFT].min()
            right = (spans[:, cv2.CC_STAT_LEFT] + spans[:, cv2.CC_STAT_WIDTH]).max()
            # Keep dots, punctuation and ascenders close to the text body.
            extension = max(5, round(letter*.73))
            region = region.copy()
            region[:, :max(0, left-extension)] = 0
            region[:, min(w,right+extension):] = 0
        x, y, width, height = cv2.boundingRect(region)
        if width:
            pad = max(3, round(letter*.19))
            boxes.append([max(0, x-pad), max(above, y1+y-pad), min(w,x+width+pad), min(below,y1+y+height+pad)])
    return boxes


def crop_line(document, box):
    """Use a native-resolution tight crop with real white margins on each side."""
    x1, y1, x2, y2 = box
    mask = document.mask[y1:y2, x1:x2]
    x, y, w, h = cv2.boundingRect(mask)
    if not w:
        return document.image.crop(tuple(box))
    crop = document.image.crop((x1+x, y1+y, x1+x+w, y1+y+h))
    pad = max(3, round(h*.17))
    line = Image.new("L", (w + 2*pad, h + 2*pad), 255)
    line.paste(crop, (pad, pad))
    return line


def rotate_boxes(boxes, size, angle):
    width, height = size
    transform = cv2.getRotationMatrix2D(((width-1)/2, (height-1)/2), angle, 1.)
    result = []
    for x1, y1, x2, y2 in boxes:
        points = cv2.transform(np.float32([[[x1,y1], [x2,y1], [x1,y2], [x2,y2]]]), transform)[0]
        left, top = np.maximum(0, np.floor(points.min(axis=0))).astype(int)
        right, bottom = np.minimum(size, np.ceil(points.max(axis=0))).astype(int)
        if left < right and top < bottom:
            result.append([int(left), int(top), int(right), int(bottom)])
    return sorted(result, key=lambda box: (box[1], box[0]))
