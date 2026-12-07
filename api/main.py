"""FastAPI application with ONNX lifespan loading and threadpool inference."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool

from mylib.image_ops import (
    adjust_brightness,
    convert_grayscale,
    get_image_info,
    image_to_bytes,
    load_image_from_bytes,
    resize_image,
    rotate_image,
)
from mylib.predictor import ONNXPetClassifier, predict_class

APP_VERSION = "0.3.0"
TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Load the ONNX model once on startup and release on shutdown."""
    application.state.classifier = ONNXPetClassifier()
    yield
    application.state.classifier = None


app = FastAPI(
    title="MLOps Image Processing & Classification API",
    version=APP_VERSION,
    lifespan=lifespan,
)
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


@app.get("/", response_class=HTMLResponse)
async def home(request: Request) -> HTMLResponse:
    """Render the landing HTML page."""
    return templates.TemplateResponse(
        request=request,
        name="home.html",
        context={"status": "healthy", "version": APP_VERSION},
    )


@app.get("/health")
async def health(request: Request) -> dict[str, object]:
    """Return service health check status and loaded model metadata."""
    classifier: ONNXPetClassifier | None = getattr(
        request.app.state,
        "classifier",
        None,
    )
    return {
        "status": "healthy",
        "version": APP_VERSION,
        "model_loaded": classifier is not None,
        "num_classes": len(classifier.classes) if classifier is not None else 0,
    }


@app.post("/predict")
async def predict_endpoint(
    request: Request,
    file: UploadFile = File(...),
    classes: str | None = Form(None),
    seed: int | None = Form(None),
) -> dict[str, object]:
    """Predict a pet breed for an uploaded image using ONNX Runtime."""
    raw = await file.read()
    classifier: ONNXPetClassifier | None = getattr(
        request.app.state,
        "classifier",
        None,
    )
    try:
        image = load_image_from_bytes(raw)
        class_list = classes.split(",") if classes else None
        result = await run_in_threadpool(
            predict_class,
            image,
            class_list,
            seed,
            classifier,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {"filename": file.filename, **result}


@app.post("/resize")
async def resize_endpoint(
    file: UploadFile = File(...),
    width: int = Form(...),
    height: int = Form(...),
) -> Response:
    """Resize an uploaded image and return it as PNG."""
    raw = await file.read()
    try:
        image = load_image_from_bytes(raw)
        resized = resize_image(image, width=width, height=height)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return Response(content=image_to_bytes(resized, fmt="PNG"), media_type="image/png")


@app.post("/preprocess")
async def preprocess_endpoint(
    file: UploadFile = File(...),
    operation: str = Form(...),
    param: float = Form(1.0),
) -> Response:
    """Apply a preprocessing operation and return the resulting PNG."""
    raw = await file.read()
    try:
        image = load_image_from_bytes(raw)
        op = operation.strip().lower()
        if op == "grayscale":
            processed = convert_grayscale(image)
        elif op == "rotate":
            processed = rotate_image(image, angle=param)
        elif op == "brightness":
            processed = adjust_brightness(image, factor=param)
        else:
            raise ValueError(
                f"Unsupported operation '{operation}'. "
                "Use 'grayscale', 'rotate', or 'brightness'."
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return Response(
        content=image_to_bytes(processed, fmt="PNG"), media_type="image/png"
    )


@app.post("/info")
async def info_endpoint(file: UploadFile = File(...)) -> dict[str, object]:
    """Return dimensions, color mode, and mean RGB values for an uploaded image."""
    raw = await file.read()
    try:
        image = load_image_from_bytes(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {"filename": file.filename, **get_image_info(image)}
