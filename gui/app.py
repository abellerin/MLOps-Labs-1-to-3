"""Gradio web interface communicating with the FastAPI backend."""

import io
import os

import gradio as gr
import httpx
from PIL import Image

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")


def _pil_to_png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def predict_image(
    image: Image.Image | None,
    classes_str: str = "",
) -> dict[str, object]:
    """Send image to POST /predict and return JSON result."""
    if image is None:
        raise gr.Error("Please upload an image first.")
    files = {"file": ("upload.png", _pil_to_png_bytes(image), "image/png")}
    data = {"classes": classes_str} if classes_str.strip() else {}
    response = httpx.post(f"{API_URL}/predict", files=files, data=data, timeout=30.0)
    response.raise_for_status()
    return response.json()


def resize_image_ui(
    image: Image.Image | None,
    width: int,
    height: int,
) -> Image.Image:
    """Send image to POST /resize and return the resized PIL Image."""
    if image is None:
        raise gr.Error("Please upload an image first.")
    files = {"file": ("upload.png", _pil_to_png_bytes(image), "image/png")}
    data = {"width": str(int(width)), "height": str(int(height))}
    response = httpx.post(f"{API_URL}/resize", files=files, data=data, timeout=30.0)
    response.raise_for_status()
    return Image.open(io.BytesIO(response.content))


def preprocess_image_ui(
    image: Image.Image | None,
    operation: str,
    param: float,
) -> Image.Image:
    """Send image to POST /preprocess and return the processed PIL Image."""
    if image is None:
        raise gr.Error("Please upload an image first.")
    files = {"file": ("upload.png", _pil_to_png_bytes(image), "image/png")}
    data = {"operation": operation, "param": str(float(param))}
    response = httpx.post(
        f"{API_URL}/preprocess",
        files=files,
        data=data,
        timeout=30.0,
    )
    response.raise_for_status()
    return Image.open(io.BytesIO(response.content))


def info_image_ui(image: Image.Image | None) -> dict[str, object]:
    """Send image to POST /info and return image metadata."""
    if image is None:
        raise gr.Error("Please upload an image first.")
    files = {"file": ("upload.png", _pil_to_png_bytes(image), "image/png")}
    response = httpx.post(f"{API_URL}/info", files=files, timeout=30.0)
    response.raise_for_status()
    return response.json()


def build_demo() -> gr.Blocks:
    """Construct the Gradio Blocks application."""
    with gr.Blocks(title="MLOps Image Studio") as demo:
        gr.Markdown("# MLOps Image Processing & Classification Studio")
        gr.Markdown(f"Connected backend: `{API_URL}`")

        with gr.Tab("Predict Class"):
            with gr.Row():
                pred_in = gr.Image(type="pil", label="Input Image")
                with gr.Column():
                    classes_in = gr.Textbox(
                        label="Candidate Classes (leave empty for all 37 pet breeds)",
                        placeholder="Optional filter: Abyssinian, Beagle, Pug",
                    )
                    pred_btn = gr.Button("Predict", variant="primary")
                    pred_out = gr.JSON(label="Prediction Result")
            pred_btn.click(
                fn=predict_image,
                inputs=[pred_in, classes_in],
                outputs=pred_out,
            )

        with gr.Tab("Resize"):
            with gr.Row():
                res_in = gr.Image(type="pil", label="Input Image")
                with gr.Column():
                    w_in = gr.Number(value=224, label="Width", precision=0)
                    h_in = gr.Number(value=224, label="Height", precision=0)
                    res_btn = gr.Button("Resize", variant="primary")
                res_out = gr.Image(type="pil", label="Resized Image")
            res_btn.click(
                fn=resize_image_ui,
                inputs=[res_in, w_in, h_in],
                outputs=res_out,
            )

        with gr.Tab("Preprocess"):
            with gr.Row():
                prep_in = gr.Image(type="pil", label="Input Image")
                with gr.Column():
                    op_in = gr.Dropdown(
                        choices=["grayscale", "rotate", "brightness"],
                        value="grayscale",
                        label="Operation",
                    )
                    param_in = gr.Slider(
                        minimum=0.1,
                        maximum=360.0,
                        value=1.0,
                        step=0.1,
                        label="Parameter (degrees for rotate, factor for brightness)",
                    )
                    prep_btn = gr.Button("Apply", variant="primary")
                prep_out = gr.Image(type="pil", label="Processed Image")
            prep_btn.click(
                fn=preprocess_image_ui,
                inputs=[prep_in, op_in, param_in],
                outputs=prep_out,
            )

        with gr.Tab("Image Info"):
            with gr.Row():
                info_in = gr.Image(type="pil", label="Input Image")
                with gr.Column():
                    info_btn = gr.Button("Inspect", variant="primary")
                    info_out = gr.JSON(label="Metadata & RGB Means")
            info_btn.click(fn=info_image_ui, inputs=info_in, outputs=info_out)

    return demo


if __name__ == "__main__":
    demo_app = build_demo()
    demo_app.launch(server_name="0.0.0.0", server_port=7860)
