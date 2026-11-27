"""Validate uploaded imagery and render review overlays."""

import base64
from io import BytesIO
import numpy as np
from PIL import Image

MAX_PIXELS = 4_194_304


def png_data(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getbuffer()).decode("ascii")


def uploaded_image(encoded):
    if not isinstance(encoded, str):
        raise ValueError("Upload both the before and after images")
    raw = base64.b64decode(encoded, validate=True)
    with Image.open(BytesIO(raw)) as image:
        if image.width * image.height > MAX_PIXELS:
            raise ValueError("Each image must contain at most 4,194,304 pixels")
        return image.copy()


def annotation(encoded, direction):
    image = uploaded_image(encoded)
    if image.mode == "L":
        pixels = np.asarray(image)
    elif image.mode == "RGB":
        active = 2 if direction == "new" else 0
        if any(high for channel, (_, high) in enumerate(image.getextrema()) if channel != active):
            raise ValueError(f"Unexpected RGB channel values in the {direction} annotation")
        pixels = np.asarray(image.getchannel(active))
    else:
        raise ValueError("Annotations must be grayscale binary masks or S2Looking RGB masks")
    if np.any((pixels != 0) & (pixels != 255)):
        raise ValueError("Annotation pixels must be 0 or 255 in the mask channel")
    return pixels == 255


def direction_overlay(directions):
    new, demolition = directions
    pixels = np.zeros((*new.shape, 4), dtype=np.uint8)
    pixels[new] = (53, 239, 135, 175)
    pixels[demolition] = (255, 130, 41, 175)
    pixels[new & demolition] = (246, 228, 99, 210)
    return png_data(Image.fromarray(pixels))


def outside_overlay(outside):
    pixels = np.zeros((*outside.shape, 4), dtype=np.uint8)
    pixels[outside] = (255, 56, 139, 225)
    return png_data(Image.fromarray(pixels))


def binary_overlay(mask):
    pixels = np.zeros((*mask.shape, 4), dtype=np.uint8)
    pixels[mask] = (143, 185, 255, 175)
    return png_data(Image.fromarray(pixels))
