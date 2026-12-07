"""Transfer learning model factory and ONNX export utilities."""

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from torchvision import models


def build_classifier(
    backbone: str,
    num_classes: int,
    dropout: float = 0.2,
    unfreeze_last_block: bool = True,
) -> nn.Module:
    """Create a pretrained classifier adapted to `num_classes`."""
    if backbone == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)
        for param in model.parameters():
            param.requires_grad = False
        if unfreeze_last_block:
            for param in model.layer4.parameters():
                param.requires_grad = True
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        return model

    if backbone == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT
        model = models.mobilenet_v3_small(weights=weights)
        for param in model.parameters():
            param.requires_grad = False
        if unfreeze_last_block:
            for param in model.features[-2:].parameters():
                param.requires_grad = True
        in_features = model.classifier[3].in_features
        model.classifier[2] = nn.Dropout(p=dropout)
        model.classifier[3] = nn.Linear(in_features, num_classes)
        return model

    raise ValueError(f"Unsupported backbone: {backbone}")


def export_to_onnx(
    model: nn.Module,
    onnx_path: str | Path,
    image_size: int = 224,
    opset_version: int = 18,
) -> Path:
    """Export a trained PyTorch classifier to ONNX (opset 18) and verify outputs."""
    out_path = Path(onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model_cpu = model.to("cpu").eval()
    dummy_input = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)

    torch.onnx.export(
        model_cpu,
        dummy_input,
        str(out_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        dynamo=False,
    )

    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)

    with torch.no_grad():
        torch_out = model_cpu(dummy_input).numpy()

    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_out = session.run(["logits"], {"input": dummy_input.numpy()})[0]
    np.testing.assert_allclose(torch_out, ort_out, rtol=1e-3, atol=1e-4)

    return out_path
