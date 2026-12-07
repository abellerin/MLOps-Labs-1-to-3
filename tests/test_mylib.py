"""Unit tests for mylib image operations and ONNX predictor."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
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
from mylib.predictor import ONNXPetClassifier, predict_class, preprocess_for_onnx


@pytest.fixture
def sample_image() -> Image.Image:
    return Image.new("RGB", (60, 40), color=(100, 150, 200))


@pytest.fixture
def mock_onnx_classifier(tmp_path: Path) -> ONNXPetClassifier:
    model_file = tmp_path / "model.onnx"
    model_file.write_bytes(b"fake-onnx")
    classes_file = tmp_path / "classes.json"
    classes_file.write_text(json.dumps(["Abyssinian", "Beagle", "Pug"]))

    fake_session = MagicMock()
    fake_input = MagicMock()
    fake_input.name = "input"
    fake_output = MagicMock()
    fake_output.name = "logits"
    fake_session.get_inputs.return_value = [fake_input]
    fake_session.get_outputs.return_value = [fake_output]
    fake_session.run.return_value = [np.array([[0.2, 2.5, 0.8]], dtype=np.float32)]

    with patch("mylib.predictor.ort.InferenceSession", return_value=fake_session):
        return ONNXPetClassifier(model_path=model_file, classes_path=classes_file)


def test_preprocess_for_onnx(sample_image: Image.Image) -> None:
    tensor = preprocess_for_onnx(sample_image)
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32

    with pytest.raises(ValueError):
        preprocess_for_onnx("not_an_image")  # type: ignore[arg-type]


def test_onnx_classifier_predictions(
    sample_image: Image.Image,
    mock_onnx_classifier: ONNXPetClassifier,
) -> None:
    res = predict_class(sample_image, classifier=mock_onnx_classifier)
    assert res["predicted_class"] == "Beagle"
    assert res["classes_evaluated"] == 3
    assert len(res["top_predictions"]) == 3  # type: ignore[arg-type]

    filtered = predict_class(
        sample_image,
        classes=["Abyssinian", "Pug"],
        classifier=mock_onnx_classifier,
    )
    assert filtered["predicted_class"] == "Pug"
    assert filtered["classes_evaluated"] == 2


def test_onnx_classifier_errors(
    sample_image: Image.Image,
    mock_onnx_classifier: ONNXPetClassifier,
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError):
        ONNXPetClassifier(model_path=tmp_path / "missing.onnx")

    missing_classes = tmp_path / "m.onnx"
    missing_classes.write_bytes(b"x")
    with pytest.raises(FileNotFoundError):
        ONNXPetClassifier(
            model_path=missing_classes,
            classes_path=tmp_path / "missing.json",
        )

    with pytest.raises(ValueError):
        mock_onnx_classifier.predict(sample_image, candidate_classes=["   "])
    with pytest.raises(ValueError):
        mock_onnx_classifier.predict(sample_image, candidate_classes=["UnknownBreed"])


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
