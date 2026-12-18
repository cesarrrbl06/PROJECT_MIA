"""Entrenamiento con transfer learning (EfficientNetB0 / ResNet50) para maligno vs. benigno.

Prueba rápida en CPU (segundos-pocos minutos):
    python src/train.py --model efficientnet_b0 --fast_dev_run

Entrenamiento real (mejor en GPU: Colab/Kaggle):
    python src/train.py --model efficientnet_b0 --loss weighted_bce --epochs 20
    python src/train.py --model resnet50 --loss focal --epochs 20

Salidas en results/<run_name>/:
    best.pt                 pesos del mejor epoch según AUC de validación
    last.pt                 pesos del último epoch
    config.json             argumentos y dispositivo usados
    history.csv             pérdida y métricas por epoch
    val_predictions.csv     probabilidades del mejor modelo en validación (para Nacho: umbral)
    test_predictions.csv    probabilidades en test (solo si se pasa --eval_test)
"""
import argparse
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from tqdm import tqdm

from dataset import build_loaders
from losses import build_loss
from models import AVAILABLE, build_model, count_params
from utils import SEED, get_device, resolve, set_seed


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Datos
    p.add_argument("--split_csv", default="splits/split.csv")
    p.add_argument("--img_dir", default="data/clean_images")
    p.add_argument("--img_size", type=int, default=224)
    # Modelo
    p.add_argument("--model", choices=AVAILABLE, default="efficientnet_b0")
    p.add_argument("--no_pretrained", action="store_true", help="No descargar pesos de ImageNet")
    p.add_argument("--freeze_backbone", action="store_true", help="Entrenar solo la cabeza")
    # Entrenamiento
    p.add_argument("--loss", choices=("weighted_bce", "focal", "bce"), default="weighted_bce")
    p.add_argument("--focal_alpha", type=float, default=0.75)
    p.add_argument("--focal_gamma", type=float, default=2.0)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=5, help="Early stopping sobre AUC de val")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--device", default=None, help="Forzar cpu/cuda/mps (por defecto: automático)")
    # Modo prueba
    p.add_argument("--fast_dev_run", action="store_true",
                   help="32 imágenes por split, batch 8, 1 epoch, 0 workers")
    p.add_argument("--subset_size", type=int, default=None,
                   help="Nº de imágenes por split (submuestra estratificada)")
    # Salida
    p.add_argument("--out_dir", default="results")
    p.add_argument("--run_name", default=None)
    p.add_argument("--eval_test", action="store_true",
                   help="Evaluar en test al final (hacerlo SOLO con el modelo definitivo)")
    args = p.parse_args()

    if args.fast_dev_run:
        args.subset_size = args.subset_size or 32
        args.batch_size, args.epochs, args.num_workers = 8, 1, 0
    return args


def binary_metrics(y_true, probs, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    probs = np.asarray(probs)
    y_pred = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
        "specificity": tn / (tn + fp) if tn + fp else float("nan"),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }
    two_classes = len(np.unique(y_true)) == 2
    out["auc_roc"] = roc_auc_score(y_true, probs) if two_classes else float("nan")
    out["auc_pr"] = average_precision_score(y_true, probs) if two_classes else float("nan")
    return out


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total, n = 0.0, 0
    for x, y, _ in tqdm(loader, desc="train", leave=False):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x).squeeze(1)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
        n += len(y)
    return total / max(n, 1)


@torch.no_grad()
def predict(model, loader, criterion, device):
    model.eval()
    total, n = 0.0, 0
    ids, ys, probs = [], [], []
    for x, y, img_ids in tqdm(loader, desc="eval", leave=False):
        x, y = x.to(device), y.to(device)
        logits = model(x).squeeze(1)
        total += criterion(logits, y).item() * len(y)
        n += len(y)
        probs.extend(torch.sigmoid(logits).cpu().tolist())
        ys.extend(y.cpu().tolist())
        ids.extend(img_ids)
    return total / max(n, 1), pd.DataFrame({"image_id": ids, "target": ys, "prob_malignant": probs})


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)

    run_name = args.run_name or f"{args.model}_{args.loss}_{datetime.now():%Y%m%d_%H%M%S}"
    if args.fast_dev_run:
        run_name = f"devrun_{run_name}"
    out_dir = resolve(args.out_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    loaders, parts = build_loaders(
        resolve(args.split_csv), resolve(args.img_dir), args.batch_size,
        args.num_workers, args.img_size, args.seed, args.subset_size,
    )
    print(f"Dispositivo: {device} | " + " | ".join(f"{s}: {len(d)}" for s, d in parts.items()))

    model = build_model(args.model, pretrained=not args.no_pretrained,
                        freeze_backbone=args.freeze_backbone).to(device)
    total, trainable = count_params(model)
    print(f"Modelo: {args.model} | parámetros {total / 1e6:.1f} M (entrenables {trainable / 1e6:.2f} M)")

    criterion, loss_info = build_loss(args.loss, parts["train"]["target"].values, device,
                                      args.focal_alpha, args.focal_gamma)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    config = {**vars(args), "device": str(device), "run_name": run_name, "loss_info": loss_info}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")

    history, best_auc, best_epoch, bad_epochs = [], -1.0, 0, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, loaders["train"], criterion, optimizer, device)
        val_loss, val_pred = predict(model, loaders["val"], criterion, device)
        scheduler.step()
        m = binary_metrics(val_pred.target, val_pred.prob_malignant)
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
               "lr": optimizer.param_groups[0]["lr"], "time_s": round(time.time() - t0, 1), **m}
        history.append(row)
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
        print(f"[{epoch}/{args.epochs}] train {train_loss:.4f} | val {val_loss:.4f} | "
              f"AUC {m['auc_roc']:.3f} | sens {m['sensitivity']:.3f} | spec {m['specificity']:.3f} | "
              f"{row['time_s']} s")

        torch.save(model.state_dict(), out_dir / "last.pt")
        # NaN (p. ej. val con una sola clase) cuenta como peor que cualquier AUC real
        score = m["auc_roc"] if not np.isnan(m["auc_roc"]) else -val_loss
        if score > best_auc:
            best_auc, best_epoch, bad_epochs = score, epoch, 0
            torch.save(model.state_dict(), out_dir / "best.pt")
            val_pred.to_csv(out_dir / "val_predictions.csv", index=False)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"Early stopping en epoch {epoch} (mejor: {best_epoch})")
                break

    print(f"Mejor epoch: {best_epoch} | AUC val: {best_auc:.4f}")

    if args.eval_test:
        model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device))
        _, test_pred = predict(model, loaders["test"], criterion, device)
        test_pred.to_csv(out_dir / "test_predictions.csv", index=False)
        mt = binary_metrics(test_pred.target, test_pred.prob_malignant)
        (out_dir / "test_metrics.json").write_text(json.dumps(mt, indent=2, default=float), encoding="utf-8")
        print("Test (umbral 0.5):", {k: round(v, 4) if isinstance(v, float) else v for k, v in mt.items()})

    print(f"Resultados en {out_dir}")


if __name__ == "__main__":
    main()
