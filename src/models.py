"""Modelos de transfer learning (torchvision) con una salida (logit binario)."""
import torch.nn as nn
from torchvision import models

AVAILABLE = ("efficientnet_b0", "resnet50")


def build_model(name: str, pretrained: bool = True, freeze_backbone: bool = False, dropout: float = 0.3):
    """Devuelve el modelo con la cabeza cambiada a 1 logit (maligno).

    pretrained=True descarga los pesos de ImageNet la primera vez (~20 MB B0, ~100 MB R50)
    y los guarda en la caché de torch (~/.cache/torch).
    freeze_backbone=True entrena solo la cabeza: mucho más rápido en CPU.
    """
    if name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.efficientnet_b0(weights=weights)
        in_f = m.classifier[1].in_features
        m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, 1))
        head = m.classifier
    elif name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        m = models.resnet50(weights=weights)
        in_f = m.fc.in_features
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, 1))
        head = m.fc
    else:
        raise ValueError(f"Modelo '{name}' no soportado. Opciones: {AVAILABLE}")

    if freeze_backbone:
        for p in m.parameters():
            p.requires_grad = False
        for p in head.parameters():
            p.requires_grad = True
    return m


def count_params(model) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
