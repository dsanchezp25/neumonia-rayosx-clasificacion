# ============================================================
# PROYECTO: Clasificación de neumonía en radiografías de tórax
# PROGRAMA 03: ENTRENAMIENTO DE LA CNN DESDE CERO (BASELINE)
#
# Objetivos:
#   1. Cargar el manifiesto de división (data_splits.json).
#   2. Construir la CNN desde cero y sus DataLoaders.
#   3. Entrenar con pérdida ponderada, AdamW y ReduceLROnPlateau.
#   4. Aplicar early stopping y guardar el mejor modelo.
#   5. Guardar histórico y curvas de entrenamiento.
# ============================================================

import json

import torch
import torch.nn as nn

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from common import (
    set_seed, get_device, system_info, load_manifest, build_loaders,
    BaselineCNN, train_model, count_trainable_parameters,
    plot_training_curves,
)
import config as cfg


def main():
    print("=" * 65)
    print("PROGRAMA 03: ENTRENAMIENTO CNN DESDE CERO (BASELINE)")
    print("=" * 65)

    device = get_device()
    info = system_info()
    print("\n1. SISTEMA")
    for k, v in info.items():
        print(f"  {k}: {v}")
    print(f"  Dispositivo de entrenamiento: {device}")

    # ---------- Datos ----------
    manifest = load_manifest()
    train_loader, val_loader, _ = build_loaders(manifest, pretrained=False)
    print(f"\n2. DATOS (train/val) cargados desde {cfg.SPLIT_FILE}")

    # ---------- Modelo ----------
    model = BaselineCNN().to(device)
    total, trainable = count_trainable_parameters(model)
    print("\n3. MODELO")
    print(f"  Arquitectura: BaselineCNN (5 bloques conv-bn-relu-pool)")
    print(f"  Parámetros totales: {total:,}")
    print(f"  Parámetros entrenables: {trainable:,}")

    # ---------- Pérdida, optimizador, scheduler ----------
    class_weights = torch.tensor(manifest["class_weights"], dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.LR_BASELINE, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=cfg.LR_FACTOR, patience=cfg.LR_PATIENCE)

    print("\n4. HIPERPARÁMETROS")
    print(f"  Épocas (máx): {cfg.EPOCHS_BASELINE}")
    print(f"  Batch size: {cfg.BATCH_SIZE}")
    print(f"  LR inicial: {cfg.LR_BASELINE}")
    print(f"  Weight decay: {cfg.WEIGHT_DECAY}")
    print(f"  Early stopping (paciencia): {cfg.PATIENCE}")
    print(f"  Pesos de clase: {manifest['class_weights']}")

    # ---------- Entrenamiento ----------
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None
    print("\n5. ENTRENAMIENTO")
    print("-" * 65)
    model, history = train_model(
        model, train_loader, val_loader, criterion, optimizer, scheduler,
        device, cfg.EPOCHS_BASELINE, cfg.PATIENCE,
        name="baseline", ckpt_dir=cfg.MODELOS_DIR, scaler=scaler,
    )

    # ---------- Guardar resultados ----------
    cfg.RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)
    hist_path = cfg.RESULTADOS_DIR / "history_baseline.json"
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    curves_path = cfg.RESULTADOS_DIR / "03_curvas_baseline.png"
    plot_training_curves(history, "CNN desde cero (baseline)", curves_path)
    print(f"\nHistórico guardado: {hist_path}")
    print(f"Curvas guardadas: {curves_path}")

    print("\n" + "=" * 65)
    print("RESUMEN BASELINE")
    print("=" * 65)
    print(f"  Mejor AUC validación: {history['best_val_auc']:.4f}")
    print(f"  Mejor época: {history['best_epoch']}")
    print(f"  Tiempo: {history['train_time_s']} s")
    print(f"  Modelo guardado: {cfg.MODELOS_DIR / 'baseline_best.pt'}")


if __name__ == "__main__":
    set_seed()
    main()
