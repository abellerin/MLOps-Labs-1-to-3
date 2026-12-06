"""Image classification logic (random baseline for Lab 1, replaceable by ONNX in Lab 3)."""

import random
from PIL import Image

DEFAULT_CLASSES = [
    "Abyssinian",
    "Bengal",
    "Birman",
    "Bombay",
    "British_Shorthair",
    "Beagle",
    "Boxer",
    "Chihuahua",
    "Pug",
    "Samoyed",
]


def predict_class(
    image: Image.Image,
    classes: list[str] | None = None,
    seed: int | None = None,
) -> dict[str, object]:
    """Return a random class prediction from the provided candidate classes."""
    if not isinstance(image, Image.Image):
        raise ValueError("Input must be a valid PIL Image.")

    candidate_classes = classes if classes is not None else DEFAULT_CLASSES
    cleaned_classes = [c.strip() for c in candidate_classes if c.strip()]
    if not cleaned_classes:
        raise ValueError("At least one valid class name must be provided.")

    rng = random.Random(seed)
    predicted = rng.choice(cleaned_classes)
    confidence = round(rng.uniform(0.50, 0.99), 4)

    return {
        "predicted_class": predicted,
        "confidence": confidence,
        "classes_evaluated": len(cleaned_classes),
    }
