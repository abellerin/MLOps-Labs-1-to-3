"""Download the @champion ONNX model from Databricks MLflow Model Registry."""

import os
from pathlib import Path

import mlflow
import onnx
from dotenv import load_dotenv


def fetch_champion_model(output_dir: str | Path = "models") -> Path:
    """Fetch registered model alias @champion and save it locally as model.onnx."""
    load_dotenv()
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)

    model_name = os.getenv(
        "MLFLOW_REGISTERED_MODEL_NAME",
        "workspace.default.oxford_pet_classifier",
    )
    model_uri = f"models:/{model_name}@champion"
    print(f"Downloading {model_uri} from {tracking_uri}...")

    onnx_model = mlflow.onnx.load_model(model_uri)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "model.onnx"
    onnx.save(onnx_model, str(out_path))
    print(f"Saved champion ONNX model to {out_path}")
    return out_path


if __name__ == "__main__":
    fetch_champion_model()
