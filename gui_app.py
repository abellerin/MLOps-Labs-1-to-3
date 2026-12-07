"""Modal deployment entrypoint for the Gradio frontend."""

import os

import modal

app = modal.App("mlops-labs-gui")

DEFAULT_API_URL = "https://abellerin--mlops-labs-api-fastapi-app.modal.run"

image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install(
        "fastapi>=0.115.0",
        "gradio>=5.0.0",
        "httpx>=0.27.0",
        "pillow>=11.0.0",
    )
    .env({"API_URL": os.getenv("API_URL", DEFAULT_API_URL)})
    .add_local_dir("gui", remote_path="/root/gui")
)


@app.function(image=image, scaledown_window=60)
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def gradio_app():
    import gradio as gr
    from fastapi import FastAPI

    from gui.app import build_demo

    demo = build_demo()
    return gr.mount_gradio_app(FastAPI(), demo, path="/")
