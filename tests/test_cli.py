"""Tests for the Click CLI commands."""

import json
from pathlib import Path

import pytest
from click.testing import CliRunner
from PIL import Image

from cli.main import cli


@pytest.fixture
def input_image_path(tmp_path: Path) -> Path:
    img_path = tmp_path / "sample.png"
    Image.new("RGB", (50, 50), color=(80, 120, 160)).save(img_path)
    return img_path


def test_cli_predict(input_image_path: Path) -> None:
    runner = CliRunner()
    res = runner.invoke(
        cli,
        [
            "predict",
            "--image-path",
            str(input_image_path),
            "--classes",
            "Beagle,Pug",
            "--seed",
            "1",
        ],
    )
    assert res.exit_code == 0
    payload = json.loads(res.output)
    assert payload["predicted_class"] in {"Beagle", "Pug"}


def test_cli_resize(input_image_path: Path, tmp_path: Path) -> None:
    out_path = tmp_path / "out" / "resized.png"
    runner = CliRunner()
    res = runner.invoke(
        cli,
        [
            "resize",
            "--image-path",
            str(input_image_path),
            "--width",
            "24",
            "--height",
            "24",
            "--output-path",
            str(out_path),
        ],
    )
    assert res.exit_code == 0
    assert out_path.exists()
    with Image.open(out_path) as out_img:
        assert out_img.size == (24, 24)


@pytest.mark.parametrize(
    "operation,param",
    [("grayscale", "1.0"), ("rotate", "90"), ("brightness", "1.2")],
)
def test_cli_preprocess(
    input_image_path: Path, tmp_path: Path, operation: str, param: str
) -> None:
    out_path = tmp_path / f"{operation}.png"
    runner = CliRunner()
    res = runner.invoke(
        cli,
        [
            "preprocess",
            "--image-path",
            str(input_image_path),
            "--operation",
            operation,
            "--param",
            param,
            "--output-path",
            str(out_path),
        ],
    )
    assert res.exit_code == 0
    assert out_path.exists()


def test_cli_info(input_image_path: Path) -> None:
    runner = CliRunner()
    res = runner.invoke(cli, ["info", "--image-path", str(input_image_path)])
    assert res.exit_code == 0
    data = json.loads(res.output)
    assert data["width"] == 50
    assert data["height"] == 50
