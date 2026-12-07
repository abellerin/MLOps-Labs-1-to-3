"""Production ONNX Runtime classifier with ImageNet preprocessing parity."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
IMAGE_SIZE = 224

DEFAULT_MODEL_PATH = Path("models/model.onnx")
DEFAULT_CLASSES_PATH = Path("models/classes.json")


def preprocess_for_onnx(image: Image.Image) -> np.ndarray:
    """Apply Resize(256), CenterCrop(224), and ImageNet normalization."""
    if not isinstance(image, Image.Image):
        raise ValueError("Input must be a valid PIL Image.")

    rgb = image.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    left = (256 - IMAGE_SIZE) // 2
    top = (256 - IMAGE_SIZE) // 2
    cropped = rgb.crop((left, top, left + IMAGE_SIZE, top + IMAGE_SIZE))

    arr = np.asarray(cropped, dtype=np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    normalized = (chw - IMAGENET_MEAN) / IMAGENET_STD
    return np.expand_dims(normalized, axis=0).astype(np.float32)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


class ONNXPetClassifier:
    """Wrapper around an ONNX Runtime session for pet breed classification."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        classes_path: str | Path = DEFAULT_CLASSES_PATH,
        providers: list[str] | None = None,
    ) -> None:
        m_path = Path(model_path)
        c_path = Path(classes_path)
        if not m_path.exists():
            raise FileNotFoundError(f"ONNX model not found at {m_path}")
        if not c_path.exists():
            raise FileNotFoundError(f"Classes file not found at {c_path}")

        self.classes: list[str] = json.loads(c_path.read_text(encoding="utf-8"))

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        sess_opts.inter_op_num_threads = 1

        available = ort.get_available_providers()
        if providers is None:
            chosen = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if "CUDAExecutionProvider" in available
                else ["CPUExecutionProvider"]
            )
        else:
            chosen = providers

        self.session = ort.InferenceSession(
            str(m_path),
            sess_options=sess_opts,
            providers=chosen,
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def predict(
        self,
        image: Image.Image,
        candidate_classes: list[str] | None = None,
        top_k: int = 3,
    ) -> dict[str, object]:
        """Run ONNX inference and return top prediction and top-k probabilities."""
        tensor = preprocess_for_onnx(image)
        logits = self.session.run([self.output_name], {self.input_name: tensor})[0][0]
        probs = _softmax(logits)

        if candidate_classes is not None:
            cleaned = [c.strip() for c in candidate_classes if c.strip()]
            if not cleaned:
                raise ValueError("At least one valid class name must be provided.")
            indices = [i for i, name in enumerate(self.classes) if name in set(cleaned)]
            if not indices:
                raise ValueError("None of the candidate classes match model labels.")
            sub_probs = probs[indices]
            sub_probs = sub_probs / np.sum(sub_probs)
            ranked = sorted(
                zip(indices, sub_probs.tolist()),
                key=lambda x: x[1],
                reverse=True,
            )
        else:
            ranked = sorted(
                enumerate(probs.tolist()),
                key=lambda x: x[1],
                reverse=True,
            )

        best_idx, best_prob = ranked[0]
        top_predictions = [
            {"class": self.classes[idx], "confidence": round(float(prob), 4)}
            for idx, prob in ranked[: max(1, top_k)]
        ]

        return {
            "predicted_class": self.classes[best_idx],
            "confidence": round(float(best_prob), 4),
            "classes_evaluated": len(ranked),
            "top_predictions": top_predictions,
        }


_DEFAULT_CLASSIFIER: ONNXPetClassifier | None = None


def get_default_classifier() -> ONNXPetClassifier:
    """Lazily initialize and cache the singleton ONNX classifier (for CLI use)."""
    global _DEFAULT_CLASSIFIER
    if _DEFAULT_CLASSIFIER is None:
        _DEFAULT_CLASSIFIER = ONNXPetClassifier()
    return _DEFAULT_CLASSIFIER


def predict_class(
    image: Image.Image,
    classes: list[str] | None = None,
    seed: int | None = None,
    classifier: ONNXPetClassifier | None = None,
) -> dict[str, object]:
    """Predict the breed of a pet image using the ONNX champion model."""
    _ = seed  # Kept for backward CLI/API signature compatibility
    model = classifier if classifier is not None else get_default_classifier()
    return model.predict(image=image, candidate_classes=classes)
