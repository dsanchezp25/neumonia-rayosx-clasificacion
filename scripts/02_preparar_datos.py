# ============================================================
# PROYECTO: Clasificación de neumonía en radiografías de tórax
# PROGRAMA 02: PREPARACIÓN DE DATOS Y DIVISIÓN ESTRATIFICADA
#
# Objetivos:
#   1. Combinar train + val oficiales (el val tiene solo 16 imgs).
#   2. Crear una división estratificada train/val (80/20) con semilla fija.
#   3. Mantener el conjunto test (624 imgs) intacto.
#   4. Calcular los pesos de clase para compensar el desbalance.
#   5. Guardar el manifiesto data_splits.json + figura de aumentación.
# ============================================================

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from common import (
    set_seed, gather_dir, stratified_split, compute_class_weights,
    plot_augmentation_demo,
)
import config as cfg
from torchvision import transforms


def main():
    print("=" * 65)
    print("PROGRAMA 02: PREPARACIÓN DE DATOS")
    print("=" * 65)

    cfg.SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    cfg.RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)

    # ---------- 1. Recoger imágenes ----------
    print("\n1. LECTURA DE IMÁGENES")
    print("-" * 65)
    train_dir = cfg.DATA_DIR / "train"
    val_dir = cfg.DATA_DIR / "val"
    test_dir = cfg.DATA_DIR / "test"

    train_p, train_l = gather_dir(train_dir)
    val_p, val_l = gather_dir(val_dir)
    test_p, test_l = gather_dir(test_dir)
    print(f"  train oficial : {len(train_p)}")
    print(f"  val oficial   : {len(val_p)}")
    print(f"  test          : {len(test_p)}")

    if not train_p or not test_p:
        raise SystemExit("ERROR: faltan imágenes en train o test.")

    # ---------- 2. Combinar y re-dividir ----------
    print("\n2. DIVISIÓN ESTRATIFICADA (train+val -> 80/20)")
    print("-" * 65)
    all_p = train_p + val_p
    all_l = train_l + val_l
    tr_p, va_p, tr_l, va_l = stratified_split(
        all_p, all_l, cfg.VAL_RATIO, cfg.SEED)
    print(f"  Nuevo train: {len(tr_p)}")
    print(f"  Nuevo val  : {len(va_p)}")
    print(f"  Test (intacto): {len(test_p)}")

    # ---------- 3. Pesos de clase ----------
    print("\n3. PESOS DE CLASE (sobre el nuevo train)")
    print("-" * 65)
    weights = compute_class_weights(tr_l, cfg.NUM_CLASES)
    for cls, w in zip(cfg.CLASES, weights):
        print(f"  {cls}: {w:.4f}")

    # ---------- 4. Guardar manifiesto ----------
    manifest = {
        "classes": cfg.CLASES,
        "train_paths": tr_p, "train_labels": tr_l,
        "val_paths": va_p, "val_labels": va_l,
        "test_paths": test_p, "test_labels": test_l,
        "class_weights": weights,
        "val_ratio": cfg.VAL_RATIO,
        "seed": cfg.SEED,
    }
    with open(cfg.SPLIT_FILE, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"\nManifiesto guardado: {cfg.SPLIT_FILE}")

    # ---------- 5. Figura de aumentación ----------
    # Transform de aumentación SIN normalizar, para visualizar en [0,1].
    aug_display = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(cfg.IMG_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
    ])
    ejemplo = tr_p[0]
    fig_aug = cfg.RESULTADOS_DIR / "02_aumentacion.png"
    plot_augmentation_demo(ejemplo, aug_display, fig_aug, n=6)
    print(f"Figura guardada: {fig_aug}")

    print("\n" + "=" * 65)
    print("PREPARACIÓN DE DATOS FINALIZADA")
    print("=" * 65)


if __name__ == "__main__":
    set_seed()
    main()
