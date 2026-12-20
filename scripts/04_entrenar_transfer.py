# ============================================================
# PROYECTO: Clasificación de neumonía en radiografías de tórax
# PROGRAMA 04: TRANSFER LEARNING + FINE-TUNING
#
# Objetivos:
#   1. Cargar un backbone preentrenado en ImageNet (DenseNet121/ResNet50).
#   2. FASE A (feature extractor): congelar backbone y entrenar la cabeza.
#   3. FASE B (fine-tuning): descongelar el backbone y reentrenar con LR baja.
#   4. Guardar modelos e históricos de cada fase.
#
# Uso:
#   python 04_entrenar_transfer.py --backbones densenet121 resnet50
#   (por defecto solo densenet121, con fine-tuning)
# ============================================================

import argparse
import json

import torch
import torch.nn as nn

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from common import (
    set_seed, get_device, system_info, load_manifest, build_loaders,
    build_transfer_model, unfreeze_backbone, train_model,
    count_trainable_parameters, plot_training_curves,
)
import config as cfg


def entrenar_fase(model, train_loader, val_loader, device, lr, epochs,
                  patience, name, class_weights):
    """Entrena una fase y devuelve (modelo, histórico)."""
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32).to(device))
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=cfg.LR_FACTOR, patience=cfg.LR_PATIENCE)
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    model, history = train_model(
        model, train_loader, val_loader, criterion, optimizer, scheduler,
        device, epochs, patience, name=name, ckpt_dir=cfg.MODELOS_DIR,
        scaler=scaler,
    )
    return model, history


def main():
    parser = argparse.ArgumentParser(description="Transfer learning + fine-tuning")
    parser.add_argument("--backbones", nargs="+",
                        default=[cfg.BACKBONE_PRINCIPAL],
                        choices=cfg.BACKBONES,
                        help="Backbones a entrenar")
    parser.add_argument("--no-finetune", action="store_true",
                        help="Saltar la fase de fine-tuning")
    parser.add_argument("--epochs-head", type=int, default=cfg.EPOCHS_TRANSFER_HEAD)
    parser.add_argument("--epochs-finetune", type=int, default=cfg.EPOCHS_FINETUNE)
    args = parser.parse_args()

    print("=" * 65)
    print("PROGRAMA 04: TRANSFER LEARNING + FINE-TUNING")
    print("=" * 65)

    device = get_device()
    info = system_info()
    print("\n1. SISTEMA")
    for k, v in info.items():
        print(f"  {k}: {v}")
    print(f"  Dispositivo: {device}")

    manifest = load_manifest()
    train_loader, val_loader, _ = build_loaders(manifest, pretrained=True)
    class_weights = manifest["class_weights"]

    cfg.RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)

    for backbone in args.backbones:
        print("\n" + "=" * 65)
        print(f"BACKBONE: {backbone}")
        print("=" * 65)

        # ---------- FASE A: feature extractor ----------
        print(f"\n2. FASE A ({backbone}): backbone congelado + cabeza nueva")
        print("-" * 65)
        model = build_transfer_model(backbone, freeze_backbone=True).to(device)
        total, trainable = count_trainable_parameters(model)
        print(f"  Parámetros totales: {total:,}")
        print(f"  Parámetros entrenables (solo cabeza): {trainable:,}")
        print(f"  LR: {cfg.LR_TRANSFER_HEAD} | Épocas (máx): {args.epochs_head}")

        name_frozen = f"{backbone}_frozen"
        model, hist_frozen = entrenar_fase(
            model, train_loader, val_loader, device,
            cfg.LR_TRANSFER_HEAD, args.epochs_head, cfg.PATIENCE,
            name_frozen, class_weights)

        with open(cfg.RESULTADOS_DIR / f"history_{name_frozen}.json", "w",
                  encoding="utf-8") as f:
            json.dump(hist_frozen, f, indent=2)
        plot_training_curves(
            hist_frozen, f"{backbone} - backbone congelado",
            cfg.RESULTADOS_DIR / f"04_curvas_{name_frozen}.png")

        if args.no_finetune:
            continue

        # ---------- FASE B: fine-tuning ----------
        print(f"\n3. FASE B ({backbone}): fine-tuning (backbone descongelado)")
        print("-" * 65)
        model = unfreeze_backbone(model, backbone)
        _, trainable = count_trainable_parameters(model)
        print(f"  Parámetros entrenables (todo): {trainable:,}")
        print(f"  LR: {cfg.LR_FINETUNE} | Épocas (máx): {args.epochs_finetune}")

        name_ft = f"{backbone}_finetuned"
        model, hist_ft = entrenar_fase(
            model, train_loader, val_loader, device,
            cfg.LR_FINETUNE, args.epochs_finetune, cfg.PATIENCE,
            name_ft, class_weights)

        with open(cfg.RESULTADOS_DIR / f"history_{name_ft}.json", "w",
                  encoding="utf-8") as f:
            json.dump(hist_ft, f, indent=2)
        plot_training_curves(
            hist_ft, f"{backbone} - fine-tuning",
            cfg.RESULTADOS_DIR / f"04_curvas_{name_ft}.png")

    print("\n" + "=" * 65)
    print("TRANSFER LEARNING FINALIZADO")
    print("Modelos guardados en:", cfg.MODELOS_DIR)
    print("=" * 65)


if __name__ == "__main__":
    set_seed()
    main()
