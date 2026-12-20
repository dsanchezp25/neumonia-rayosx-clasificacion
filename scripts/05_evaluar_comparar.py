# ============================================================
# PROYECTO: Clasificación de neumonía en radiografías de tórax
# PROGRAMA 05: EVALUACIÓN EN TEST Y COMPARACIÓN DE MODELOS
#
# Objetivos:
#   1. Cargar todos los modelos entrenados disponibles.
#   2. Evaluar cada uno sobre el conjunto test (intacto).
#   3. Calcular accuracy, precision, recall, F1, AUC y matriz de confusión.
#   4. Comparar visualmente (barras + ROC superpuestas).
#   5. Guardar comparacion_metricas.json para el reporte final.
# ============================================================

import json

import torch

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from common import (
    set_seed, get_device, system_info, load_manifest, build_loaders,
    BaselineCNN, build_transfer_model, evaluate_test,
    plot_confusion_matrix, plot_roc_multi, plot_metric_bars,
)
import config as cfg

# Importar pyplot DESPUÉS de common (que fija el backend Agg).
import matplotlib.pyplot as plt


# (nombre_mostrar, prefijo_archivo, backbone, usa_normalizacion_imagenet)
CONFIG_MODELOS = [
    ("CNN desde cero", "baseline", None, False),
    ("DenseNet121 congelado", "densenet121_frozen", "densenet121", True),
    ("DenseNet121 fine-tuning", "densenet121_finetuned", "densenet121", True),
    ("ResNet50 congelado", "resnet50_frozen", "resnet50", True),
    ("ResNet50 fine-tuning", "resnet50_finetuned", "resnet50", True),
]


def cargar_modelo(prefix, backbone, device):
    """Reconstruye la arquitectura y carga los pesos entrenados."""
    if prefix == "baseline":
        model = BaselineCNN()
    else:
        model = build_transfer_model(backbone, freeze_backbone=False)
    ruta = cfg.MODELOS_DIR / f"{prefix}_best.pt"
    model.load_state_dict(torch.load(ruta, map_location="cpu"))
    model.to(device)
    model.eval()
    return model


def main():
    print("=" * 65)
    print("PROGRAMA 05: EVALUACIÓN Y COMPARACIÓN DE MODELOS")
    print("=" * 65)

    device = get_device()
    info = system_info()
    print("\n1. SISTEMA")
    for k, v in info.items():
        print(f"  {k}: {v}")

    manifest = load_manifest()
    print(f"\n2. TEST: {len(manifest['test_paths'])} imágenes (intacto)")

    # Un DataLoader de test por cada tipo de normalización.
    test_scratch = build_loaders(manifest, pretrained=False)[2]
    test_imagenet = build_loaders(manifest, pretrained=True)[2]

    cfg.RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)

    filas_comparacion = []   # para barras
    roc_list = []            # para ROC superpuesta
    resumen = []             # para el JSON

    print("\n3. EVALUACIÓN EN TEST")
    print("-" * 65)

    for display, prefix, backbone, imagenet in CONFIG_MODELOS:
        ckpt = cfg.MODELOS_DIR / f"{prefix}_best.pt"
        if not ckpt.exists():
            print(f"  [SKIP] {prefix} no encontrado ({ckpt})")
            continue

        model = cargar_modelo(prefix, backbone, device)
        loader = test_imagenet if imagenet else test_scratch
        m = evaluate_test(model, loader, device)

        print(f"\n  {display}")
        print(f"    Accuracy : {m['accuracy']:.4f}")
        print(f"    AUC      : {m['auc']:.4f}")
        print(f"    F1-macro : {m['macro_f1']:.4f}")
        print(f"    Precision: NORMAL {m['precision'][0]:.4f} | "
              f"PNEUMONIA {m['precision'][1]:.4f}")
        print(f"    Recall   : NORMAL {m['recall'][0]:.4f} | "
              f"PNEUMONIA {m['recall'][1]:.4f}")

        plot_confusion_matrix(
            m["confusion_matrix"], cfg.CLASES,
            f"Matriz de confusión - {display}",
            cfg.RESULTADOS_DIR / f"05_matriz_{prefix}.png")

        filas_comparacion.append(
            (display, m["accuracy"], m["auc"], m["macro_f1"]))
        roc_list.append((display, m["fpr"], m["tpr"], m["auc"]))
        resumen.append({
            "modelo": display,
            "archivo": f"{prefix}_best.pt",
            "accuracy": m["accuracy"],
            "auc": m["auc"],
            "macro_f1": m["macro_f1"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "confusion_matrix": m["confusion_matrix"],
        })

    # ---------- Figuras comparativas ----------
    print("\n4. FIGURAS COMPARATIVAS")
    print("-" * 65)
    plot_metric_bars(filas_comparacion, cfg.RESULTADOS_DIR / "05_comparacion_metricas.png")
    print("  Guardada: 05_comparacion_metricas.png")
    plot_roc_multi(roc_list, cfg.RESULTADOS_DIR / "05_curvas_roc.png")
    print("  Guardada: 05_curvas_roc.png")

    # ---------- Comparación de históricos (AUC de validación) ----------
    fig, ax = plt.subplots(figsize=(9, 5))
    for display, prefix, _, _ in CONFIG_MODELOS:
        hist_path = cfg.RESULTADOS_DIR / f"history_{prefix}.json"
        if not hist_path.exists():
            continue
        with open(hist_path, "r", encoding="utf-8") as f:
            hist = json.load(f)
        ax.plot(hist["epoch"], hist["val_auc"], marker="o", label=display)
    ax.set_xlabel("Época")
    ax.set_ylabel("AUC de validación")
    ax.set_title("Evolución del AUC de validación por modelo")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(cfg.RESULTADOS_DIR / "05_evolucion_auc.png", dpi=150,
                bbox_inches="tight")
    plt.close(fig)
    print("  Guardada: 05_evolucion_auc.png")

    # ---------- Guardar JSON ----------
    with open(cfg.RESULTADOS_DIR / "comparacion_metricas.json", "w",
              encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=2)
    print("\n  Guardado: comparacion_metricas.json")

    print("\n" + "=" * 65)
    print("EVALUACIÓN FINALIZADA")
    print("=" * 65)


if __name__ == "__main__":
    set_seed()
    main()
