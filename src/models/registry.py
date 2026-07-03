"""Build the paper's six backbones from torchvision, with the head re-targeted to 9 classes.

Lineup (Tables 9-12): resnet18 (heavy baseline), efficientnet_v2_s, shufflenet_v2_x1_0,
shufflenet_v2_x0_5, mobilenet_v2, mobilenet_v3_small (the winner).

`pretrained=False` reproduces the paper (train from scratch). `pretrained=True` loads
ImageNet weights for a stronger baseline — pair it with input normalization (the
dataset honours models.pretrained for that).
"""
from __future__ import annotations

import torch.nn as nn


def _replace_head(model: nn.Module, name: str, num_classes: int) -> nn.Module:
    """Swap each architecture's final classifier layer for a fresh `num_classes` head."""
    if name == "resnet18":
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif name in ("shufflenet_v2_x1_0", "shufflenet_v2_x0_5"):
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif name == "mobilenet_v2":
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif name == "mobilenet_v3_small":
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif name == "efficientnet_v2_s":
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    else:
        raise ValueError(f"Unknown model '{name}'")
    return model


def build_model(name: str, num_classes: int = 9, pretrained: bool = False) -> nn.Module:
    """Construct a backbone by name with a 9-class head."""
    import torchvision.models as tvm

    weights = "DEFAULT" if pretrained else None
    ctor = {
        "resnet18": tvm.resnet18,
        "efficientnet_v2_s": tvm.efficientnet_v2_s,
        "shufflenet_v2_x1_0": tvm.shufflenet_v2_x1_0,
        "shufflenet_v2_x0_5": tvm.shufflenet_v2_x0_5,
        "mobilenet_v2": tvm.mobilenet_v2,
        "mobilenet_v3_small": tvm.mobilenet_v3_small,
    }
    if name not in ctor:
        raise ValueError(f"Unknown model '{name}'. Known: {sorted(ctor)}")
    model = ctor[name](weights=weights)
    return _replace_head(model, name, num_classes)
