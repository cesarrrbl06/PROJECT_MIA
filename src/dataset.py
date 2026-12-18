"""Dataset y DataLoaders a partir de splits/split.csv y las imágenes limpias."""
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from utils import seed_worker

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_transforms(train: bool, img_size: int = 224):
    if train:
        # Augmentation suave: las lesiones no tienen orientación fija
        return T.Compose([
            T.Resize((img_size, img_size)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(20),
            T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class HAMDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_dir: Path, transform):
        self.ids = df["image_id"].tolist()
        self.targets = df["target"].astype("float32").tolist()
        self.img_dir = Path(img_dir)
        self.transform = transform

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        path = self.img_dir / f"{self.ids[i]}.jpg"
        img = Image.open(path).convert("RGB")
        return self.transform(img), torch.tensor(self.targets[i]), self.ids[i]


def stratified_subset(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Submuestra pequeña con las dos clases (para --fast_dev_run)."""
    if n >= len(df):
        return df
    n_pos = max(1, round(n * df["target"].mean()))
    pos = df[df.target == 1].sample(min(n_pos, (df.target == 1).sum()), random_state=seed)
    neg = df[df.target == 0].sample(n - len(pos), random_state=seed)
    return pd.concat([pos, neg]).sample(frac=1, random_state=seed)


def build_loaders(split_csv, img_dir, batch_size, num_workers, img_size, seed, subset_size=None):
    df = pd.read_csv(split_csv)
    img_dir = Path(img_dir)

    parts = {s: df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test")}
    if subset_size:
        parts = {s: stratified_subset(d, subset_size, seed) for s, d in parts.items()}

    missing = [i for d in parts.values() for i in d.image_id if not (img_dir / f"{i}.jpg").exists()]
    if missing:
        raise FileNotFoundError(f"Faltan {len(missing)} imágenes en {img_dir} (p. ej. {missing[:3]})")

    g = torch.Generator().manual_seed(seed)
    loaders = {}
    for s, d in parts.items():
        loaders[s] = DataLoader(
            HAMDataset(d, img_dir, get_transforms(s == "train", img_size)),
            batch_size=batch_size,
            shuffle=(s == "train"),
            num_workers=num_workers,
            worker_init_fn=seed_worker,
            generator=g,
            pin_memory=torch.cuda.is_available(),
        )
    return loaders, parts
