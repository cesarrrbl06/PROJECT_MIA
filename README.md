# PROJECT MIA – Detección de melanoma en HAM10000

Sistema de apoyo al diagnóstico (CAD) para Atención Primaria: clasifica imágenes dermatoscópicas
como **maligno** (`mel`, `bcc`, `akiec`) o **benigno** (`nv`, `bkl`, `vasc`, `df`), con eliminación
de vello y mapas de calor Grad-CAM.

Equipo: César, Álvaro, Nacho y Jorge.

> 👉 **Antes de tocar nada, lee la guía de trabajo del equipo (PDF compartido en el grupo)**: cómo
> clonar, dónde están los datos, cómo entrenar en Colab y cómo subir tus cambios sin pisar a nadie.

## Estructura

```
PROJECT_MIA-/
├── data/                              ← NO se sube a GitHub. Se copia del Drive "MIA project"
│   ├── raw_images/                    10.015 JPG originales de HAM10000
│   ├── clean_images/                  imágenes preprocesadas (sin vello ni reflejos, CLAHE)
│   ├── HAM10000_metadata.csv          metadata original
│   └── HAM10000_clean_metadata.csv    metadata + target + blur_score
├── notebooks/
│   ├── 01_preprocessing.ipynb         preprocesado (Nacho): vello, reflejos, CLAHE, blur_score
│   └── 02_splits_and_training.ipynb   partición + entrenamiento en Colab (César)
├── src/
│   ├── utils.py                       semillas, dispositivo (cuda/mps/cpu), mapeo binario
│   ├── make_splits.py                 partición fija por lesion_id → splits/split.csv
│   ├── dataset.py                     Dataset, transforms y DataLoaders
│   ├── models.py                      EfficientNetB0 / ResNet50 con pesos de ImageNet
│   ├── losses.py                      BCE ponderada y Focal Loss
│   └── train.py                       entrenamiento + validación + guardado de pesos
├── splits/
│   └── split.csv                      partición común (SÍ va a GitHub, la usamos los cuatro)
├── results/                           una carpeta por ejecución (los .pt van al Drive, no aquí)
├── requirements.txt
└── .gitignore
```

Regla de oro: **código en GitHub, datos y pesos en Drive, entrenamiento en Colab.**

## Instalación rápida

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # solo en portátil sin GPU
pip install -r requirements.txt
```

## Uso

```sh
# 1) Partición (UNA sola vez; se sube splits/split.csv y ya no se toca)
python src/make_splits.py

# 2) Prueba rápida en CPU: 32 imágenes por split, batch 8, 1 epoch
python src/train.py --model efficientnet_b0 --fast_dev_run

# 3) Entrenamiento real (Colab/Kaggle con GPU)
python src/train.py --model efficientnet_b0 --loss weighted_bce --epochs 20 --run_name effb0_wbce
python src/train.py --model resnet50 --loss focal --epochs 20 --run_name r50_focal

# 4) Solo con el modelo definitivo: evaluar en test
python src/train.py --model efficientnet_b0 --loss weighted_bce --epochs 20 --eval_test
```

Opciones útiles: `--subset_size N`, `--freeze_backbone`, `--no_pretrained`, `--device cpu`,
`--batch_size`, `--lr`, `--patience`, `--run_name`.

## Decisiones técnicas

- Partición 70/15/15 **por `lesion_id`**, estratificada por `dx`, semilla 42. `make_splits.py`
  comprueba que ninguna lesión cae en dos conjuntos.
- `target` se recalcula siempre desde `dx` (`vasc` es benigno).
- Desbalanceo: `weighted_bce` (pos_weight = benignos/malignos del train) o `focal` (α=0.75, γ=2).
- Mejor epoch según **AUC-ROC de validación**; early stopping con paciencia 5.
- El test no se toca hasta el modelo final. El umbral se elige sobre `val_predictions.csv`
  priorizando la **sensibilidad del maligno**.

## Cita del dataset

Tschandl, P., Rosendahl, C. & Kittler, H. *The HAM10000 dataset, a large collection of
multi-source dermatoscopic images of common pigmented skin lesions.* Scientific Data 5, 180161 (2018).
