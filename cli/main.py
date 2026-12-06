"""Command-line interface built with Click."""

import json
from pathlib import Path

import click
from PIL import Image

from mylib.image_ops import (
    adjust_brightness,
    convert_grayscale,
    get_image_info,
    resize_image,
    rotate_image,
)
from mylib.predictor import predict_class


@click.group()
def cli() -> None:
    """MLOps Image Processing & Prediction CLI."""


@cli.command("predict")
@click.option(
    "--image-path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Path to input image.",
)
@click.option(
    "--classes",
    default=None,
    type=str,
    help="Comma-separated list of candidate classes.",
)
@click.option(
    "--seed",
    default=None,
    type=int,
    help="Optional random seed for reproducibility.",
)
def predict_cmd(image_path: Path, classes: str | None, seed: int | None) -> None:
    """Predict a class for the given image."""
    with Image.open(image_path) as img:
        rgb_img = img.convert("RGB")
        class_list = classes.split(",") if classes else None
        result = predict_class(rgb_img, classes=class_list, seed=seed)
    click.echo(json.dumps(result))


@cli.command("resize")
@click.option(
    "--image-path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Path to input image.",
)
@click.option("--width", required=True, type=int, help="Target width in pixels.")
@click.option("--height", required=True, type=int, help="Target height in pixels.")
@click.option(
    "--output-path",
    required=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Destination path for resized image.",
)
def resize_cmd(image_path: Path, width: int, height: int, output_path: Path) -> None:
    """Resize an image and save it to disk."""
    with Image.open(image_path) as img:
        resized = resize_image(img.convert("RGB"), width=width, height=height)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        resized.save(output_path)
    click.echo(f"Saved resized image ({width}x{height}) to {output_path}")


@cli.command("preprocess")
@click.option(
    "--image-path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Path to input image.",
)
@click.option(
    "--operation",
    required=True,
    type=click.Choice(["grayscale", "rotate", "brightness"], case_sensitive=False),
    help="Preprocessing operation to apply.",
)
@click.option(
    "--param",
    default=1.0,
    type=float,
    help="Parameter for operation (degrees for rotate, factor for brightness).",
)
@click.option(
    "--output-path",
    required=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Destination path for processed image.",
)
def preprocess_cmd(
    image_path: Path, operation: str, param: float, output_path: Path
) -> None:
    """Apply an image preprocessing transformation."""
    with Image.open(image_path) as img:
        rgb_img = img.convert("RGB")
        op = operation.lower()
        if op == "grayscale":
            processed = convert_grayscale(rgb_img)
        elif op == "rotate":
            processed = rotate_image(rgb_img, angle=param)
        else:
            processed = adjust_brightness(rgb_img, factor=param)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        processed.save(output_path)
    click.echo(f"Applied '{op}' and saved to {output_path}")


@cli.command("info")
@click.option(
    "--image-path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Path to input image.",
)
def info_cmd(image_path: Path) -> None:
    """Display metadata and channel statistics for an image."""
    with Image.open(image_path) as img:
        info = get_image_info(img)
    click.echo(json.dumps(info))


if __name__ == "__main__":
    cli()
