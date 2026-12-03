import cv2
import numpy as np
import torch
from PIL import Image


class CharacterPreprocessor:

    def __init__(self, size=28, inner_size=20):
        self.size = size
        self.inner_size = inner_size

    def preprocess(self, image):

        if isinstance(image, Image.Image):
            image = np.array(image.convert("RGB"))

        if image is None or image.size == 0:
            raise ValueError("Invalid image")

        # Convert to grayscale
        if image.ndim == 3:
            if image.shape[2] == 4:
                image = cv2.cvtColor(
                    image, cv2.COLOR_RGBA2GRAY
                )
            else:
                image = cv2.cvtColor(
                    image, cv2.COLOR_RGB2GRAY
                )

        gray = np.clip(image, 0, 255).astype(np.uint8)

        if min(gray.shape) < 3:
            raise ValueError("Image is too small")

        # Detect blank images
        if int(gray.max()) - int(gray.min()) < 15:
            raise ValueError("Blank or low-contrast image")

        # Detect background polarity
        border = np.concatenate([
            gray[0, :],
            gray[-1, :],
            gray[:, 0],
            gray[:, -1]
        ])

        if np.median(border) > 127:
            inverted = 255 - gray
        else:
            inverted = gray.copy()

        # Remove minor noise
        blurred = cv2.GaussianBlur(inverted, (3, 3), 0)

        # Thresholding
        threshold, binary = cv2.threshold(
            blurred,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        # Find foreground
        coords = cv2.findNonZero(binary)

        if coords is None:
            raise ValueError("No handwriting detected")

        x, y, w, h = cv2.boundingRect(coords)

        foreground_pixels = cv2.countNonZero(binary)

        if foreground_pixels < 5:
            raise ValueError("Insufficient handwriting")

        # Crop while retaining grayscale information
        cropped = inverted[y:y+h, x:x+w].copy()

        mask = binary[y:y+h, x:x+w]
        cropped[mask == 0] = 0

        # Resize while preserving aspect ratio
        scale = self.inner_size / max(w, h)

        new_w = max(1, round(w * scale))
        new_h = max(1, round(h * scale))

        resized = cv2.resize(
            cropped,
            (new_w, new_h),
            interpolation=(
                cv2.INTER_AREA
                if scale < 1
                else cv2.INTER_LINEAR
            )
        )

        # Create 28x28 canvas
        canvas = np.zeros(
            (self.size, self.size),
            dtype=np.uint8
        )

        offset_x = (self.size - new_w) // 2
        offset_y = (self.size - new_h) // 2

        canvas[
            offset_y:offset_y + new_h,
            offset_x:offset_x + new_w
        ] = resized

        # Center using image moments
        moments = cv2.moments(canvas)

        if moments["m00"] > 0:

            cx = moments["m10"] / moments["m00"]
            cy = moments["m01"] / moments["m00"]

            dx = np.clip(
                (self.size - 1) / 2 - cx,
                -offset_x,
                self.size - offset_x - new_w
            )

            dy = np.clip(
                (self.size - 1) / 2 - cy,
                -offset_y,
                self.size - offset_y - new_h
            )

            matrix = np.float32([
                [1, 0, dx],
                [0, 1, dy]
            ])

            canvas = cv2.warpAffine(
                canvas,
                matrix,
                (self.size, self.size)
            )

        # Normalize and create model tensor
        tensor = torch.from_numpy(
            canvas.astype(np.float32) / 255.0
        ).unsqueeze(0).unsqueeze(0)

        return {
            "tensor": tensor,
            "original": image,
            "grayscale": gray,
            "inverted": inverted,
            "binary": binary,
            "cropped": cropped,
            "normalized": canvas,
            "bounding_box": [x, y, w, h],
            "threshold": float(threshold),
            "foreground_ratio": float(
                foreground_pixels / binary.size
            )
        }