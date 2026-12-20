# ============================================================
# PROYECTO: Clasificación de neumonía en radiografías de tórax
# PROGRAMA 00: DESCARGA Y PREPARACIÓN DEL DATASET
#
# Descarga el dataset "Chest X-Ray Images (Pneumonia)" desde
# Hugging Face (espejo oficial del dataset de Kermany et al.),
# SIN necesidad de cuenta, y reconstruye la estructura de carpetas
# en data/chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}.
#
# Requiere: pip install datasets
#
# Alternativa con Kaggle (requiere API key): ver README.md.
# ============================================================

import argparse
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / "data"
DEST = DATA_DIR / "chest_xray"

# Mapeo de splits de HF -> nombres de carpeta usados por el proyecto.
SPLIT_MAP = {
    "train": "train",
    "validation": "val",
    "test": "test",
}


def descargar_desde_hf() -> None:
    from datasets import load_dataset

    print("Cargando dataset desde Hugging Face "
          "(hf-vision/chest-xray-pneumonia)...")
    print("(la primera vez descarga ~1.2 GB en formato Parquet)")
    ds = load_dataset("hf-vision/chest-xray-pneumonia")

    # Característica de etiqueta: ClassLabel con nombres ["NORMAL","PNEUMONIA"].
    feat = ds["train"].features["label"]
    if hasattr(feat, "names") and feat.names is not None:
        names = [str(n).upper() for n in feat.names]

        def to_name(label):
            return names[int(label)]
    else:
        def to_name(label):
            return str(label).upper()

    for src, dst_name in SPLIT_MAP.items():
        if src not in ds:
            print(f"  [AVISO] split '{src}' no disponible, se omite.")
            continue
        split = ds[src]
        print(f"\nGuardando split '{src}' -> {dst_name}/ ...")
        for i, row in enumerate(split):
            label = to_name(row["label"])
            img = row["image"].convert("RGB")
            out_dir = DEST / dst_name / label
            out_dir.mkdir(parents=True, exist_ok=True)
            img.save(out_dir / f"{i:06d}.jpeg")
            if (i + 1) % 500 == 0:
                print(f"  {dst_name}: {i + 1} imágenes guardadas...")


def verificar() -> None:
    print("\nVerificación:")
    for split in ("train", "val", "test"):
        for cls in ("NORMAL", "PNEUMONIA"):
            d = DEST / split / cls
            n = len(list(d.glob("*"))) if d.is_dir() else 0
            print(f"  {split}/{cls}: {n}")
    print("\n  Referencia esperada: train NORMAL 1341 / PNEUMONIA 3875; "
          "val 8/8; test 234/390")


def main() -> None:
    parser = argparse.ArgumentParser(description="Descarga del dataset")
    parser.add_argument("--forzar", action="store_true",
                        help="Re-descargar aunque ya exista el dataset")
    args = parser.parse_args()

    print("=" * 65)
    print("PROGRAMA 00: DESCARGA DEL DATASET")
    print("=" * 65)

    ya_existe = DEST.is_dir() and (DEST / "train" / "NORMAL").is_dir()
    if ya_existe and not args.forzar:
        print(f"El dataset ya existe en {DEST}")
        verificar()
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    descargar_desde_hf()

    print(f"\nDataset preparado en: {DEST}")
    verificar()

    print("\n" + "=" * 65)
    print("DESCARGA FINALIZADA. Siguiente paso: python 01_explorar_dataset.py")
    print("=" * 65)


if __name__ == "__main__":
    main()
