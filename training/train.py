"""Hyperparameter tuning with Optuna, MLflow tracking, and ONNX registration."""

import argparse
import copy
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import mlflow.onnx
import numpy as np
import onnx
import optuna
import torch
import torch.nn as nn
from dotenv import load_dotenv
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from training.dataset import IMAGE_SIZE, create_dataloaders
from training.model import build_classifier, export_to_onnx


def get_device() -> torch.device:
    """Select CUDA GPU if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """Run one training epoch and return (loss, accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, list[int], list[int]]:
    """Evaluate model on a DataLoader and return loss, accuracy, targets, preds."""
    model.eval()
    running_loss = 0.0
    all_targets: list[int] = []
    all_preds: list[int] = []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * labels.size(0)
        preds = outputs.argmax(dim=1)
        all_targets.extend(labels.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())

    total = len(all_targets)
    acc = sum(int(t == p) for t, p in zip(all_targets, all_preds)) / total
    return running_loss / total, acc, all_targets, all_preds


def save_confusion_matrix(
    targets: list[int],
    preds: list[int],
    out_path: Path,
) -> Path:
    """Render and save a confusion matrix PNG."""
    cm = confusion_matrix(targets, preds)
    fig, ax = plt.subplots(figsize=(10, 10))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=ax, include_values=False, cmap="Blues", colorbar=True)
    ax.set_title("Oxford-IIIT Pet Test Confusion Matrix")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_experiment(n_trials: int = 6, epochs: int = 5, data_dir: str = "data") -> None:
    """Execute Optuna tuning, evaluate best model on test, and export ONNX."""
    load_dotenv()

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)

    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "oxford-pets-mlops")
    mlflow.set_experiment(experiment_name)

    registered_model_name = os.getenv(
        "MLFLOW_REGISTERED_MODEL_NAME",
        "oxford_pet_classifier",
    )

    device = get_device()
    print(f"Using device: {device} | MLflow URI: {tracking_uri}")

    best_state: dict[str, object] = {"val_acc": -1.0, "weights": None, "params": None}
    class_names: list[str] = []

    with mlflow.start_run(run_name="optuna-pet-classifier-study"):
        mlflow.log_params(
            {
                "n_trials": n_trials,
                "epochs_per_trial": epochs,
                "device": str(device),
                "dataset": "OxfordIIITPet",
            }
        )

        def objective(trial: optuna.Trial) -> float:
            nonlocal class_names
            backbone = trial.suggest_categorical(
                "backbone",
                ["resnet18", "mobilenet_v3_small"],
            )
            lr = trial.suggest_float("lr", 1e-4, 3e-3, log=True)
            weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)
            dropout = trial.suggest_float("dropout", 0.1, 0.5)
            batch_size = trial.suggest_categorical("batch_size", [32, 64])
            unfreeze = trial.suggest_categorical("unfreeze_last_block", [True, False])

            train_loader, val_loader, _, classes = create_dataloaders(
                data_dir=data_dir,
                batch_size=batch_size,
            )
            class_names = classes

            model = build_classifier(
                backbone=backbone,
                num_classes=len(classes),
                dropout=dropout,
                unfreeze_last_block=unfreeze,
            ).to(device)

            criterion = nn.CrossEntropyLoss()
            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=lr,
                weight_decay=weight_decay,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=epochs,
            )

            trial_best_acc = 0.0
            trial_best_weights = copy.deepcopy(model.state_dict())

            with mlflow.start_run(
                run_name=f"trial-{trial.number}-{backbone}",
                nested=True,
            ):
                mlflow.log_params(trial.params)
                for epoch in range(1, epochs + 1):
                    tr_loss, tr_acc = train_one_epoch(
                        model,
                        train_loader,
                        criterion,
                        optimizer,
                        device,
                    )
                    val_loss, val_acc, _, _ = evaluate_model(
                        model,
                        val_loader,
                        criterion,
                        device,
                    )
                    scheduler.step()

                    mlflow.log_metrics(
                        {
                            "train_loss": tr_loss,
                            "train_acc": tr_acc,
                            "val_loss": val_loss,
                            "val_acc": val_acc,
                        },
                        step=epoch,
                    )

                    if val_acc > trial_best_acc:
                        trial_best_acc = val_acc
                        trial_best_weights = copy.deepcopy(model.state_dict())

                mlflow.log_metric("best_val_acc", trial_best_acc)

            if trial_best_acc > float(best_state["val_acc"]):
                best_state["val_acc"] = trial_best_acc
                best_state["weights"] = trial_best_weights
                best_state["params"] = dict(trial.params)

            return trial_best_acc

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=n_trials)

        best_params = best_state["params"]
        assert isinstance(best_params, dict)
        mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
        mlflow.log_metric("best_val_acc", float(best_state["val_acc"]))

        # Rebuild best model and evaluate ONCE on the held-out test set
        _, _, test_loader, class_names = create_dataloaders(
            data_dir=data_dir,
            batch_size=int(best_params["batch_size"]),
        )
        best_model = build_classifier(
            backbone=str(best_params["backbone"]),
            num_classes=len(class_names),
            dropout=float(best_params["dropout"]),
            unfreeze_last_block=bool(best_params["unfreeze_last_block"]),
        ).to(device)
        best_model.load_state_dict(best_state["weights"])  # type: ignore[arg-type]

        criterion = nn.CrossEntropyLoss()
        test_loss, test_acc, targets, preds = evaluate_model(
            best_model,
            test_loader,
            criterion,
            device,
        )
        test_f1 = float(f1_score(targets, preds, average="macro"))
        mlflow.log_metrics(
            {
                "test_loss": test_loss,
                "test_acc": test_acc,
                "test_macro_f1": test_f1,
            }
        )
        print(
            f"Best val_acc={best_state['val_acc']:.4f} | "
            f"Test acc={test_acc:.4f} | Test macro-F1={test_f1:.4f}"
        )

        # Save artifacts locally & log to MLflow
        models_dir = Path("models")
        models_dir.mkdir(parents=True, exist_ok=True)

        classes_path = models_dir / "classes.json"
        classes_path.write_text(json.dumps(class_names, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(classes_path), artifact_path="metadata")

        cm_path = save_confusion_matrix(
            targets, preds, models_dir / "confusion_matrix.png"
        )
        mlflow.log_artifact(str(cm_path), artifact_path="evaluation")

        onnx_path = export_to_onnx(
            best_model,
            models_dir / "model.onnx",
            image_size=IMAGE_SIZE,
            opset_version=18,
        )
        onnx_proto = onnx.load(str(onnx_path))

        sample_in = np.random.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE).astype(np.float32)
        with torch.no_grad():
            sample_out = (
                best_model.to("cpu").eval()(torch.from_numpy(sample_in)).numpy()
            )
        signature = infer_signature(sample_in, sample_out)

        model_info = mlflow.onnx.log_model(
            onnx_model=onnx_proto,
            artifact_path="onnx_model",
            signature=signature,
            registered_model_name=registered_model_name,
        )

        client = MlflowClient()
        version = model_info.registered_model_version
        if version is not None:
            client.set_registered_model_alias(
                name=registered_model_name,
                alias="champion",
                version=str(version),
            )
            print(f"Registered '{registered_model_name}' v{version} as @champion")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Oxford-IIIT Pet classifier")
    parser.add_argument("--n-trials", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--data-dir", type=str, default="data")
    args = parser.parse_args()
    run_experiment(n_trials=args.n_trials, epochs=args.epochs, data_dir=args.data_dir)
