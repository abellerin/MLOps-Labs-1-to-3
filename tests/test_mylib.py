"""Unit tests for mylib image operations and predictor."""

import pytest
from PIL import Image

from mylib.image_ops import (
    adjust_brightness,
    convert_grayscale,
    get_image_info,
    image_to_bytes,
    load_image_from_bytes,
    resize_image,
    rotate_image,
)
from mylib.predictor import DEFAULT_CLASSES, predict_class


@pytest.fixture
def sample_image() -> Image.Image:
    return Image.new("RGB", (60, 40), color=(100, 150, 200))


def test_predict_class_defaults(sample_image: Image.Image) -> None:
    result = predict_class(sample_image, seed=42)
    assert result["predicted_class"] in DEFAULT_CLASSES
    assert 0.5 <= result["confidence"] <= 0.99
    assert result["classes_evaluated"] == len(DEFAULT_CLASSES)


def test_predict_class_custom(sample_image: Image.Image) -> None:
    result = predict_class(sample_image, classes=["Cat", "Dog"], seed=7)
    assert result["predicted_class"] in {"Cat", "Dog"}
    assert result["classes_evaluated"] == 2


def test_predict_class_invalid_inputs(sample_image: Image.Image) -> None:
    with pytest.raises(ValueError):
        predict_class("not_an_image")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        predict_class(sample_image, classes=["   ", ""])


def test_bytes_roundtrip(sample_image: Image.Image) -> None:
    raw = image_to_bytes(sample_image, fmt="PNG")
    reloaded = load_image_from_bytes(raw)
    assert reloaded.size == (60, 40)
    assert reloaded.mode == "RGB"


def test_load_image_invalid_bytes() -> None:
    with pytest.raises(ValueError):
        load_image_from_bytes(b"")
    with pytest.raises(ValueError):
        load_image_from_bytes(b"not-valid-image-bytes")


def test_resize_image(sample_image: Image.Image) -> None:
    resized = resize_image(sample_image, 32, 32)
    assert resized.size == (32, 32)
    with pytest.raises(ValueError):
        resize_image(sample_image, 0, 32)


def test_preprocessing_ops(sample_image: Image.Image) -> None:
    gray = convert_grayscale(sample_image)
    assert gray.mode == "RGB"
    r, g, b = gray.getpixel((0, 0))
    assert r == g == b

    rotated = rotate_image(sample_image, 90)
    assert rotated.size == (40, 60)

    brighter = adjust_brightness(sample_image, 1.5)
    assert brighter.getpixel((0, 0))[0] > sample_image.getpixel((0, 0))[0]

    with pytest.raises(ValueError):
        adjust_brightness(sample_image, 0.0)


def test_get_image_info(sample_image: Image.Image) -> None:
    info = get_image_info(sample_image)
    assert info["width"] == 60
    assert info["height"] == 40
    assert info["mode"] == "RGB"
    assert info["mean_rgb"] == [100.0, 150.0, 200.0]
