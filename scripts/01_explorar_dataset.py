# ============================================================
# PROYECTO: Clasificación de neumonía en radiografías de tórax
# PROGRAMA 01: EXPLORACIÓN DEL DATASET
#
# Objetivos:
#   1. Mostrar la configuración del sistema (CUDA, PyTorch).
#   2. Verificar la estructura del dataset descargado.
#   3. Contar imágenes por partición y por clase.
#   4. Calcular el desbalance de clases.
#   5. Guardar figuras: distribución y muestras de ejemplo.
#
# Dataset: Chest X-Ray Images (Pneumonia) - Kermany et al.
# ============================================================

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from common import (
    set_seed, system_info, count_images,
    plot_class_distribution, plot_sample_grid, IMG_EXTS,
)
import config as cfg


def main():
    print("=" * 65)
    print("PROGRAMA 01: EXPLORACIÓN DEL DATASET")
    print("=" * 65)

    # ---------- 1. Sistema ----------
    print("\n1. CONFIGURACIÓN DEL SISTEMA")
    print("-" * 65)
    info = system_info()
    for k, v in info.items():
        print(f"  {k}: {v}")

    # ---------- 2. Verificación del dataset ----------
    print("\n2. VERIFICACIÓN DEL DATASET")
    print("-" * 65)
    print("Directorio esperado:", cfg.DATA_DIR)
    if not cfg.DATA_DIR.exists():
        raise SystemExit(
            "ERROR: No existe el directorio del dataset.\n"
            f"  Esperado: {cfg.DATA_DIR}\n"
            "  Descárgalo siguiendo las instrucciones del README.md "
            "(vía Kaggle o Mendeley)."
        )

    # ---------- 3. Conteo por partición y clase ----------
    print("\n3. NÚMERO DE IMÁGENES POR PARTICIÓN Y CLASE")
    print("-" * 65)
    counts = count_images(cfg.DATA_DIR)
    total = 0
    for split, by_cls in counts.items():
        subtotal = sum(by_cls.values())
        total += subtotal
        detalle = ", ".join(f"{c}={n}" for c, n in by_cls.items())
        print(f"  {split:5s}: {subtotal:5d} imágenes  ({detalle})")
    print(f"  TOTAL : {total:5d} imágenes")

    # ---------- 4. Desbalance de clases ----------
    print("\n4. DESBALANCE DE CLASES (train)")
    print("-" * 65)
    train_by_cls = counts["train"]
    normal = train_by_cls["NORMAL"]
    neumonia = train_by_cls["PNEUMONIA"]
    mayor = max(normal, neumonia)
    menor = min(normal, neumonia)
    print(f"  NORMAL   : {normal}")
    print(f"  PNEUMONIA: {neumonia}")
    if menor > 0:
        print(f"  Ratio de desbalance: {mayor / menor:.2f} : 1")

    # ---------- 5. Valores esperados (verificación de descarga) ----------
    print("\n5. VALORES ESPERADOS (referencia)")
    print("-" * 65)
    print("  train: NORMAL 1341 / PNEUMONIA 3875  (5216)")
    print("  val  : NORMAL 8    / PNEUMONIA 8     (16)")
    print("  test : NORMAL 234  / PNEUMONIA 390   (624)")
    print("  (pequeñas variaciones son aceptables según la versión)")

    # ---------- 6. Figuras ----------
    cfg.RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)

    fig_dist = cfg.RESULTADOS_DIR / "01_distribucion_clases.png"
    plot_class_distribution(counts, fig_dist)
    print(f"\nFigura guardada: {fig_dist}")

    # Muestras: 4 imágenes de cada clase desde train.
    muestras = {}
    for cls in cfg.CLASES:
        d = cfg.DATA_DIR / "train" / cls
        imagenes = sorted(
            [p for p in d.glob("*") if p.suffix.lower() in IMG_EXTS])[:4]
        muestras[cls] = [str(p) for p in imagenes]
    fig_muestras = cfg.RESULTADOS_DIR / "01_muestras_dataset.png"
    plot_sample_grid(muestras, cfg.CLASES,
                     "Muestras del dataset (train)", fig_muestras, n_per_class=4)
    print(f"Figura guardada: {fig_muestras}")

    print("\n" + "=" * 65)
    print("EXPLORACIÓN FINALIZADA")
    print("=" * 65)


if __name__ == "__main__":
    set_seed()
    main()
