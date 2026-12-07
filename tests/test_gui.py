"""Unit tests for the Gradio GUI client functions."""

import io
from unittest.mock import MagicMock, patch

import gradio as gr
import pytest
from PIL import Image

from gui.app import (
    build_demo,
    info_image_ui,
    predict_image,
    preprocess_image_ui,
    resize_image_ui,
)


@pytest.fixture
def sample_pil() -> Image.Image:
    return Image.new("RGB", (32, 32), color=(120, 60, 200))


def _png_bytes(width: int = 16, height: int = 16) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(10, 20, 30)).save(buf, format="PNG")
    return buf.getvalue()


def test_gui_missing_image_raises() -> None:
    with pytest.raises(gr.Error):
        predict_image(None, "")
    with pytest.raises(gr.Error):
        resize_image_ui(None, 32, 32)
    with pytest.raises(gr.Error):
        preprocess_image_ui(None, "grayscale", 1.0)
    with pytest.raises(gr.Error):
        info_image_ui(None)


@patch("gui.app.httpx.post")
def test_predict_and_info_ui(mock_post: MagicMock, sample_pil: Image.Image) -> None:
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"predicted_class": "Pug", "confidence": 0.91}
    mock_post.return_value = mock_resp

    res = predict_image(sample_pil, "Pug,Beagle")
    assert res["predicted_class"] == "Pug"

    mock_resp.json.return_value = {"width": 32, "height": 32}
    info = info_image_ui(sample_pil)
    assert info["width"] == 32


@patch("gui.app.httpx.post")
def test_resize_and_preprocess_ui(
    mock_post: MagicMock,
    sample_pil: Image.Image,
) -> None:
    mock_resp = MagicMock()
    mock_resp.content = _png_bytes(16, 16)
    mock_post.return_value = mock_resp

    resized = resize_image_ui(sample_pil, 16, 16)
    assert resized.size == (16, 16)

    processed = preprocess_image_ui(sample_pil, "grayscale", 1.0)
    assert processed.size == (16, 16)


def test_build_demo() -> None:
    demo = build_demo()
    assert isinstance(demo, gr.Blocks)
