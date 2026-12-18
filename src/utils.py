"""Utilidades compartidas: semillas, dispositivo, mapeo de etiquetas y rutas."""
import os
import random
from pathlib import Path

import numpy as np

# Raíz del repo (src/..) para que los scripts funcionen desde cualquier carpeta
ROOT = Path(__file__).resolve().parents[1]

# Mapeo binario acordado por el grupo
MALIGNANT = ["mel", "bcc", "akiec"]
BENIGN = ["nv", "bkl", "vasc", "df"]
CLASS_NAMES = ["benign", "malignant"]

SEED = 42


def to_binary(dx: str) -> int:
    """1 = maligno/premaligno (mel, bcc, akiec), 0 = benigno (nv, bkl, vasc, df)."""
    if dx in MALIGNANT:
        return 1
    if dx in BENIGN:
        return 0
    raise ValueError(f"Diagnóstico desconocido: {dx}")


def set_seed(seed: int = SEED) -> None:
    """Fija todas las semillas para que los resultados sean reproducibles."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """Semilla por worker del DataLoader."""
    import torch

    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_device(force: str | None = None):
    """cuda > mps > cpu, salvo que se fuerce uno con --device."""
    import torch

    if force:
        return torch.device(force)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve(path: str | Path) -> Path:
    """Rutas relativas se interpretan desde la raíz del repo."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p
