"""Modal deployment entrypoint for the FastAPI ONNX backend."""

import modal

app = modal.App("mlops-labs-api")

# Option of CPU, minimal cost: image = modal.Image.debian_slim(python_version="3.13")
# For GPU deployment:
image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install(
        "fastapi>=0.115.0",
        "jinja2>=3.1.4",
        "numpy>=2.1.0",
        "onnxruntime-gpu>=1.20.0",
        "pillow>=11.0.0",
        "python-multipart>=0.0.12",
    )
    .add_local_dir("mylib", remote_path="/root/mylib")
    .add_local_dir("api", remote_path="/root/api")
    .add_local_dir("templates", remote_path="/root/templates")
    .add_local_dir("models", remote_path="/root/models")
)


@app.function(image=image, gpu="T4", scaledown_window=60)
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def fastapi_app():
    from api.main import app as web_app

    return web_app
