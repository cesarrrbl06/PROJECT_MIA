"""Partición fija Train/Val/Test por lesion_id, estratificada.

Cada lesión puede tener varias imágenes. Se reparte a nivel de LESIÓN (nunca de
imagen) para que ninguna lesión aparezca en dos conjuntos (fuga de datos).
La estratificación se hace por el diagnóstico `dx` de la lesión, así cada
conjunto conserva la proporción de las 7 clases y, por tanto, también la binaria.

Uso:
    python src/make_splits.py
    python src/make_splits.py --metadata data/HAM10000_clean_metadata.csv --val 0.15 --test 0.15
"""
import argparse

import pandas as pd
from sklearn.model_selection import train_test_split

from utils import SEED, resolve, to_binary


def make_splits(df: pd.DataFrame, val_frac: float, test_frac: float, seed: int) -> pd.DataFrame:
    # Una fila por lesión. Comprobamos que cada lesión tiene un único dx.
    n_dx = df.groupby("lesion_id")["dx"].nunique()
    if (n_dx > 1).any():
        raise ValueError(f"{(n_dx > 1).sum()} lesiones tienen más de un dx")
    lesions = df.groupby("lesion_id", as_index=False)["dx"].first()

    # 1) Test separado del resto
    trval, test = train_test_split(
        lesions, test_size=test_frac, stratify=lesions["dx"], random_state=seed
    )
    # 2) Val separado de train (fracción relativa a lo que queda)
    rel_val = val_frac / (1 - test_frac)
    train, val = train_test_split(
        trval, test_size=rel_val, stratify=trval["dx"], random_state=seed
    )

    split_of = {}
    for name, part in (("train", train), ("val", val), ("test", test)):
        split_of.update(dict.fromkeys(part["lesion_id"], name))

    out = df.copy()
    out["split"] = out["lesion_id"].map(split_of)
    out["target"] = out["dx"].map(to_binary)  # se recalcula siempre desde dx
    return out


def check_no_leakage(df: pd.DataFrame) -> None:
    per_lesion = df.groupby("lesion_id")["split"].nunique()
    assert (per_lesion == 1).all(), "Hay lesiones repartidas en varios splits"


def summary(df: pd.DataFrame) -> str:
    lines = []
    for s in ("train", "val", "test"):
        d = df[df.split == s]
        lines.append(
            f"{s:5s}: {len(d):5d} imágenes | {d.lesion_id.nunique():5d} lesiones | "
            f"maligno {d.target.mean() * 100:5.2f} %"
        )
    lines.append("\nImágenes por clase y split:")
    lines.append(pd.crosstab(df["dx"], df["split"])[["train", "val", "test"]].to_string())
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metadata", default="data/HAM10000_clean_metadata.csv")
    p.add_argument("--out_dir", default="splits")
    p.add_argument("--val", type=float, default=0.15)
    p.add_argument("--test", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()

    df = pd.read_csv(resolve(args.metadata))
    out = make_splits(df, args.val, args.test, args.seed)
    check_no_leakage(out)

    out_dir = resolve(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["image_id", "lesion_id", "dx", "target", "split"]
    out[cols].to_csv(out_dir / "split.csv", index=False)

    text = summary(out)
    (out_dir / "split_summary.txt").write_text(
        f"seed={args.seed} val={args.val} test={args.test}\n{text}\n", encoding="utf-8"
    )
    print(text)
    print(f"\nGuardado en {out_dir / 'split.csv'}")


if __name__ == "__main__":
    main()
