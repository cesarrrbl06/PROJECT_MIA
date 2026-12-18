# data/

Esta carpeta **no se sube a GitHub** (solo este README). Cópiala del Drive **"MIA project" → data/**
para que quede así:

```
data/
├── raw_images/                    10.015 JPG originales
├── clean_images/                  imágenes preprocesadas (salida de notebooks/01_preprocessing.ipynb)
├── HAM10000_metadata.csv
└── HAM10000_clean_metadata.csv    con la columna target corregida (vasc = benigno)
```

Si te basta con entrenar, solo necesitas `clean_images/` y `HAM10000_clean_metadata.csv`.
