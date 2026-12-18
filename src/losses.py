"""Pérdidas para el desbalanceo (~20 % maligno)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal loss binaria (Lin et al., 2017) sobre logits.

    alpha: peso de la clase positiva (maligno). gamma: cuánto se reduce el peso
    de los ejemplos fáciles.
    """

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = torch.exp(-bce)  # probabilidad asignada a la clase correcta
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        return (alpha_t * (1 - p_t) ** self.gamma * bce).mean()


def build_loss(name: str, train_targets, device, focal_alpha=0.75, focal_gamma=2.0):
    """'weighted_bce': pos_weight = n_benignos / n_malignos del train.
    'focal': FocalLoss. 'bce': sin corrección (para la ablación)."""
    if name == "weighted_bce":
        t = torch.as_tensor(train_targets, dtype=torch.float32)
        n_pos = t.sum().clamp(min=1)
        pos_weight = (len(t) - n_pos) / n_pos
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device)), {"pos_weight": round(pos_weight.item(), 3)}
    if name == "focal":
        return FocalLoss(focal_alpha, focal_gamma), {"alpha": focal_alpha, "gamma": focal_gamma}
    if name == "bce":
        return nn.BCEWithLogitsLoss(), {}
    raise ValueError(f"Pérdida '{name}' no soportada")
