# ============================================================
# PROYECTO: Clasificación de neumonía en radiografías de tórax
# PROGRAMA 06: DEMO DE INFERENCIA + GRAD-CAM
#
# Objetivos:
#   1. Cargar el mejor modelo de transfer learning (fine-tuning).
#   2. Clasificar una imagen y mostrar las probabilidades por clase.
#   3. Generar el mapa de calor Grad-CAM (interpretabilidad).
#   4. Servir como DEMOSTRACIÓN PRÁCTICA para la presentación (criterio 09).
#
# Uso:
#   python 06_demo_gradcam.py                          # 4 ejemplos de test
#   python 06_demo_gradcam.py --imagen ruta/a/imagen.jpg
# ============================================================

import argparse

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from common import (
    set_seed, get_device, load_manifest, build_transfer_model,
)
import config as cfg

# Importar pyplot DESPUÉS de common (que fija el backend Agg).
import matplotlib.pyplot as plt


def gradcam(model, input_tensor, class_idx, backbone):
    """Calcula el mapa de calor Grad-CAM de la clase indicada.

    Nota: se usa `torch.autograd.grad` sobre la activación capturada en lugar
    de un backward hook, porque el ReLU inplace de DenseNet121 provoca el error
    "Output 0 of BackwardHookFunctionBackward is a view and is being modified
    inplace" (ver NOTAS_EJECUCION.md).
    """
    model.eval()
    if backbone == "densenet121":
        target = model.features.norm5
    elif backbone == "resnet50":
        target = model.layer4[-1]
    else:
        raise ValueError(f"Backbone no soportado para Grad-CAM: {backbone}")

    activations = {}

    def fwd_hook(m, i, o):
        # Snapshot de la activación (pre-ReLU inplace) y referencia al tensor
        # en el grafo para calcular el gradiente con autograd.grad.
        activations["act"] = o.detach().clone()
        activations["src"] = o

    h = target.register_forward_hook(fwd_hook)

    logits = model(input_tensor)
    score = logits[0, class_idx]
    model.zero_grad()
    grads = torch.autograd.grad(score, activations["src"], retain_graph=False)[0]
    h.remove()

    acts = activations["act"]      # [1, C, H, W]
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = (weights * acts).sum(dim=1, keepdim=True)
    cam = F.relu(cam)
    cam = F.interpolate(cam, size=input_tensor.shape[-2:],
                        mode="bilinear", align_corners=False)
    cam = cam.squeeze().detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam


def inferir_y_gradcam(model, device, img_path, backbone):
    """Devuelve (imagen_display, cam, probs) para una imagen."""
    prep = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(cfg.IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(cfg.IMAGENET_MEAN, cfg.IMAGENET_STD),
    ])
    disp = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(cfg.IMG_SIZE),
        transforms.ToTensor(),
    ])

    img = Image.open(img_path).convert("RGB")
    tensor = prep(img).unsqueeze(0).to(device)
    disp_np = disp(img).permute(1, 2, 0).numpy()  # [0,1] HxWx3

    with torch.no_grad():
        logits = model(tensor)
    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    pred = int(probs.argmax())

    cam = gradcam(model, tensor, pred, backbone)
    return disp_np, cam, probs, pred


def main():
    parser = argparse.ArgumentParser(description="Demo de inferencia + Grad-CAM")
    parser.add_argument("--imagen", type=str, default=None,
                        help="Ruta a una imagen concreta")
    parser.add_argument("--modelo", type=str,
                        default=f"{cfg.BACKBONE_PRINCIPAL}_finetuned",
                        help="Prefijo del modelo (en modelos/)")
    parser.add_argument("--backbone", type=str,
                        default=cfg.BACKBONE_PRINCIPAL,
                        choices=["densenet121", "resnet50"])
    args = parser.parse_args()

    print("=" * 65)
    print("PROGRAMA 06: DEMO DE INFERENCIA + GRAD-CAM")
    print("=" * 65)

    device = get_device()
    ruta_modelo = cfg.MODELOS_DIR / f"{args.modelo}_best.pt"
    if not ruta_modelo.exists():
        raise SystemExit(f"ERROR: no existe {ruta_modelo}. Entrena primero (script 04).")

    model = build_transfer_model(args.backbone, freeze_backbone=False)
    model.load_state_dict(torch.load(ruta_modelo, map_location="cpu"))
    model.to(device).eval()
    print(f"Modelo cargado: {ruta_modelo.name}")

    cfg.RESULTADOS_DIR.mkdir(parents=True, exist_ok=True)

    # ---------- Seleccionar imágenes ----------
    if args.imagen:
        imagenes = [args.imagen]
        etiquetas = ["?"]
    else:
        manifest = load_manifest()
        # 2 NORMAL + 2 PNEUMONIA del test
        normales = [p for p, l in zip(manifest["test_paths"], manifest["test_labels"]) if l == 0][:2]
        neumonias = [p for p, l in zip(manifest["test_paths"], manifest["test_labels"]) if l == 1][:2]
        imagenes = normales + neumonias
        etiquetas = ["NORMAL", "NORMAL", "PNEUMONIA", "PNEUMONIA"]

    # ---------- Procesar ----------
    n = len(imagenes)
    fig, axes = plt.subplots(n, 2, figsize=(10, 4 * n))
    if n == 1:
        axes = axes[None, :]

    for i, (path, lab) in enumerate(zip(imagenes, etiquetas)):
        disp_np, cam, probs, pred = inferir_y_gradcam(model, device, path, args.backbone)
        heatmap = plt.get_cmap("jet")(cam)[:, :, :3]
        overlay = np.clip(0.5 * disp_np + 0.5 * heatmap, 0, 1)

        axes[i, 0].imshow(disp_np)
        axes[i, 0].set_title(f"Original (real: {lab})", fontsize=9)
        axes[i, 0].axis("off")

        axes[i, 1].imshow(overlay)
        axes[i, 1].set_title(
            f"Grad-CAM -> {cfg.CLASES[pred]}  "
            f"(N {probs[0]:.2f} / P {probs[1]:.2f})", fontsize=9)
        axes[i, 1].axis("off")

        print(f"\n{path}")
        print(f"  NORMAL   : {probs[0]:.4f}")
        print(f"  PNEUMONIA: {probs[1]:.4f}")
        print(f"  Predicción: {cfg.CLASES[pred]}")

    fig.suptitle("Demostración: clasificación + Grad-CAM", fontsize=14)
    plt.tight_layout()
    salida = cfg.RESULTADOS_DIR / "06_demo_gradcam.png"
    plt.savefig(salida, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nFigura guardada: {salida}")


if __name__ == "__main__":
    set_seed()
    main()
