"""Shared V5 transformations, calibration and category-preserving probability fusion."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F

CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
BASE_VIEW_AFFINES = tuple(
    cv2.getRotationMatrix2D((13.5, 13.5), angle, scale)
    + np.float64([[0, 0, dx], [0, 0, 0]])
    for angle, scale, dx in ((-5, 1.03, .6), (5, .97, -.6))
)


def transform_tensor(pixels, variant):
    if variant == "standard" or variant == "multiview":
        return pixels
    base = pixels.numpy()[0, 0]
    if variant == "stroke":
        active = np.uint8(base > .25)
        distances = cv2.distanceTransform(active, cv2.DIST_L2, 3)
        radius = np.percentile(distances[active > 0], 85) if active.any() else 0
        cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        if 0 < radius <= 1:
            base = cv2.addWeighted(base, .56, cv2.dilate(base, cross), .44, 0)
        elif radius >= 2.8:
            base = cv2.addWeighted(base, .60, cv2.erode(base, cross), .40, 0)
    else:
        moment = cv2.moments(base)
        if moment["m00"] == 0:
            return pixels
        x = moment["m10"] / moment["m00"]
        y = moment["m01"] / moment["m00"]
        left, top, width, height = cv2.boundingRect(np.uint8(base > .08))
        fx = (left + (width - 1) / 2) if width else x
        fy = (top + (height - 1) / 2) if height else y
        center_x, center_y = (.72 * x + .28 * fx, .72 * y + .28 * fy)
        scale = 1.13 if variant == "larger" else 1
        matrix = np.float32([[scale, 0, 13.5 - scale * center_x],
                             [0, scale, 13.5 - scale * center_y]])
        base = cv2.warpAffine(base, matrix, (28, 28), flags=cv2.INTER_LINEAR)
    return torch.from_numpy(base)[None, None]


def views_for(pixels, variant):
    pixels = transform_tensor(pixels, variant)
    if variant != "multiview":
        return pixels
    views = [pixels]
    source = pixels.numpy()[0, 0]
    for matrix in BASE_VIEW_AFFINES:
        moved = cv2.warpAffine(source, matrix, (28, 28), flags=cv2.INTER_LINEAR)
        views.append(torch.from_numpy(moved)[None, None])
    return torch.cat(views)


def average_views(per_view):
    return per_view[0] if len(per_view) == 1 else .5 * per_view[0] + .5 * per_view[1:].mean(0)


def fuse_digits(probabilities, specialist_probabilities, gate=.48, blend=.55):
    """Reallocate existing digit mass without transferring it from letters."""
    mass = probabilities[..., :10].sum(dim=-1, keepdim=True)
    redistribution = (1 - blend) * probabilities[..., :10] + blend * mass * specialist_probabilities
    digits = torch.where(mass >= gate, redistribution, probabilities[..., :10])
    return torch.cat((digits, probabilities[..., 10:]), dim=-1)


def augment_batch(images, generator, amount=.72):
    """Apply bounded, feature-preserving appearance changes to selected samples."""
    count = len(images)
    draw = torch.rand((count, 11), generator=generator)
    enabled = draw[:, 0] < amount
    theta = (draw[:, 1] - .5) * .30
    scale = .88 + .26 * draw[:, 2]
    shear = (draw[:, 3] - .5) * .13
    cosine, sine = theta.cos() / scale, theta.sin() / scale
    matrix = torch.stack((cosine, -sine + shear, (draw[:, 4] - .5) * .23,
                          sine, cosine, (draw[:, 5] - .5) * .23), dim=-1).reshape(-1, 2, 3)
    grid = F.affine_grid(matrix, images.shape, align_corners=False)
    shifted = F.grid_sample(images, grid, padding_mode="zeros", align_corners=False)
    thick = F.max_pool2d(shifted, 3, stride=1, padding=1)
    thin = -F.max_pool2d(-shifted, 3, stride=1, padding=1)
    weight = (.24 + .34 * draw[:, 6])[:, None, None, None]
    morph = torch.where((draw[:, 7] < .56)[:, None, None, None], thin, thick)
    softened = shifted.lerp(morph, weight)
    shifted = torch.where((draw[:, 8] < .48)[:, None, None, None], softened, shifted)
    blur = F.avg_pool2d(shifted, 3, stride=1, padding=1)
    shifted = shifted.lerp(blur, (.31 * draw[:, 9])[:, None, None, None])
    shifted *= (.58 + .46 * draw[:, 10])[:, None, None, None]
    return torch.where(enabled[:, None, None, None], shifted.clamp(0, 1), images)

