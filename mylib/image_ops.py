"""Image loading, serialization, resizing, and preprocessing utilities."""

from io import BytesIO

import numpy as np
from PIL import Image, ImageEnhance, UnidentifiedImageError


def load_image_from_bytes(data: bytes) -> Image.Image:
    """Decode raw bytes into an RGB PIL Image."""
    if not data:
        raise ValueError("Empty image payload.")
    try:
        img = Image.open(BytesIO(data))
        return img.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Invalid or corrupted image file.") from exc


def image_to_bytes(image: Image.Image, fmt: str = "PNG") -> bytes:
    """Encode a PIL Image into raw bytes."""
    buffer = BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


def resize_image(image: Image.Image, width: int, height: int) -> Image.Image:
    """Resize an image to (width, height) using Lanczos resampling."""
    if width <= 0 or height <= 0:
        raise ValueError("Width and height must be positive integers.")
    return image.resize((width, height), Image.Resampling.LANCZOS)


def convert_grayscale(image: Image.Image) -> Image.Image:
    """Convert an image to grayscale while preserving 3-channel RGB mode."""
    return image.convert("L").convert("RGB")


def rotate_image(image: Image.Image, angle: float) -> Image.Image:
    """Rotate an image counter-clockwise by `angle` degrees."""
    return image.rotate(angle, expand=True)


def adjust_brightness(image: Image.Image, factor: float) -> Image.Image:
    """Adjust image brightness (1.0 = original, <1.0 darker, >1.0 brighter)."""
    if factor <= 0:
        raise ValueError("Brightness factor must be greater than 0.")
    enhancer = ImageEnhance.Brightness(image)
    return enhancer.enhance(factor)


def get_image_info(image: Image.Image) -> dict[str, object]:
    """Extract basic dimensions, color mode, and per-channel mean intensity."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    channel_means = [round(float(arr[:, :, i].mean()), 2) for i in range(3)]
    return {
        "width": image.width,
        "height": image.height,
        "mode": image.mode,
        "mean_rgb": channel_means,
    }
