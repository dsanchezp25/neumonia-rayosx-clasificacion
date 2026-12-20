# ============================================================
# PROYECTO: Clasificación de neumonía en radiografías de tórax
# MÓDULO COMÚN: utilidades, modelos, entrenamiento y evaluación
#
# Framework: PyTorch + torchvision
# Contiene:
#   - Configuración de semilla y dispositivo
#   - Utilidades de dataset (conteo, división, manifiesto)
#   - Transforms (aumentación / evaluación)
#   - Modelos: CNN desde cero y transfer learning
#   - Bucle de entrenamiento (AMP, early stopping, checkpoint)
#   - Evaluación y métricas (sklearn)
#   - Funciones de visualización (matplotlib, modo headless)
# ============================================================

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import (
    densenet121, resnet50, DenseNet121_Weights, ResNet50_Weights,
)
from PIL import Image

import matplotlib
matplotlib.use("Agg")  # sin interfaz gráfica (entorno headless)
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

import config as cfg


IMG_EXTS = {".jpg", ".jpeg", ".png"}


# ============================================================
# SEMILLA Y DISPOSITIVO
# ============================================================

def set_seed(seed: int = cfg.SEED) -> None:
    """Fija todas las semillas para reproducibilidad (criterio 08)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Devuelve el mejor dispositivo disponible (CUDA > MPS > CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def system_info() -> dict:
    """Resumen del sistema para el reporte de reproducibilidad."""
    device = get_device()
    info = {
        "pytorch": torch.__version__,
        "dispositivo": str(device),
        "cuda_disponible": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["cuda_version"] = torch.version.cuda
    return info


# ============================================================
# DATASET: CONTEO Y DIVISIÓN
# ============================================================

def count_images(root, splits=("train", "val", "test"), classes=cfg.CLASES) -> dict:
    """Cuenta imágenes por partición y por clase."""
    root = Path(root)
    res = {}
    for split in splits:
        res[split] = {}
        for cls in classes:
            d = root / split / cls
            n = 0
            if d.exists():
                n = len([p for p in d.glob("*") if p.suffix.lower() in IMG_EXTS])
            res[split][cls] = n
    return res


def gather_dir(dir_path, classes=cfg.CLASES):
    """Recoge (ruta, etiqueta) de todas las imágenes de una partición."""
    paths, labels = [], []
    for cls_idx, cls in enumerate(classes):
        d = Path(dir_path) / cls
        if not d.exists():
            continue
        for p in sorted(d.glob("*")):
            if p.suffix.lower() in IMG_EXTS:
                paths.append(str(p.resolve()))
                labels.append(cls_idx)
    return paths, labels


def stratified_split(paths, labels, val_ratio, seed):
    """División estratificada (mantiene proporción de clases)."""
    return train_test_split(
        paths, labels, test_size=val_ratio,
        stratify=labels, random_state=seed,
    )


def compute_class_weights(labels, num_classes) -> list:
    """Pesos balanceados (inversos a la frecuencia) para la pérdida."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts = np.where(counts == 0, 1.0, counts)  # evita división por cero
    total = counts.sum()
    weights = total / (num_classes * counts)
    return weights.tolist()


def load_manifest(path=cfg.SPLIT_FILE) -> dict:
    """Carga el manifiesto de división (data_splits.json)."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================
# DATASET CLASE
# ============================================================

class ChestXrayDataset(Dataset):
    """Dataset a partir de listas de rutas y etiquetas (manifiesto)."""

    def __init__(self, paths, labels, transform=None):
        self.paths = list(paths)
        self.labels = list(labels)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx]


# ============================================================
# TRANSFORMS (AUMENTACIÓN / EVALUACIÓN)
# ============================================================

def get_transforms(pretrained: bool):
    """
    Devuelve (train_transform, eval_transform).

    - pretrained=True  -> normalización ImageNet (backbones preentrenados).
    - pretrained=False -> normalización [-1, 1] (CNN desde cero).

    Aumentación SOLO en train. Sin flip vertical (la anatomía torácica
    no es invariante a ese eje).
    """
    if pretrained:
        normalize = transforms.Normalize(cfg.IMAGENET_MEAN, cfg.IMAGENET_STD)
    else:
        normalize = transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])

    train = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(cfg.IMG_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        normalize,
    ])

    eval_t = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(cfg.IMG_SIZE),
        transforms.ToTensor(),
        normalize,
    ])

    return train, eval_t


def build_loaders(manifest, pretrained, batch_size=cfg.BATCH_SIZE,
                  num_workers=cfg.NUM_WORKERS):
    """Construye train/val/test DataLoaders a partir del manifiesto."""
    train_t, eval_t = get_transforms(pretrained)

    train_ds = ChestXrayDataset(manifest["train_paths"], manifest["train_labels"], train_t)
    val_ds = ChestXrayDataset(manifest["val_paths"], manifest["val_labels"], eval_t)
    test_ds = ChestXrayDataset(manifest["test_paths"], manifest["test_labels"], eval_t)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader, test_loader


# ============================================================
# MODELOS
# ============================================================

class BaselineCNN(nn.Module):
    """CNN desde cero: 5 bloques conv-bn-relu-pool + cabeza densa."""

    def __init__(self, num_classes=cfg.NUM_CLASES, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32),
            nn.ReLU(inplace=True), nn.MaxPool2d(2),          # 112
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),
            nn.ReLU(inplace=True), nn.MaxPool2d(2),          # 56
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128),
            nn.ReLU(inplace=True), nn.MaxPool2d(2),          # 28
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256),
            nn.ReLU(inplace=True), nn.MaxPool2d(2),          # 14
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512),
            nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d(1),  # 1
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_transfer_model(backbone: str, num_classes=cfg.NUM_CLASES,
                         freeze_backbone: bool = True, dropout: float = 0.2):
    """
    Construye un modelo de transfer learning sobre un backbone preentrenado
    en ImageNet, sustituyendo la cabeza por una nueva de `num_classes`.

    - freeze_backbone=True  -> el backbone queda congelado (feature extractor).
    - freeze_backbone=False -> el backbone queda descongelado (fine-tuning).
    """
    if backbone == "densenet121":
        model = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1)
        if freeze_backbone:
            for p in model.features.parameters():
                p.requires_grad = False
        in_feat = model.classifier.in_features
        model.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_feat, num_classes),
        )
    elif backbone == "resnet50":
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        if freeze_backbone:
            for p in model.parameters():
                p.requires_grad = False
        in_feat = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_feat, num_classes),
        )
    else:
        raise ValueError(f"Backbone no soportado: {backbone}")
    return model


def unfreeze_backbone(model, backbone: str):
    """Descongela el backbone para la fase de fine-tuning."""
    if backbone == "densenet121":
        for p in model.features.parameters():
            p.requires_grad = True
    elif backbone == "resnet50":
        for p in model.parameters():
            p.requires_grad = True
    return model


def count_trainable_parameters(model) -> tuple:
    """Devuelve (parámetros totales, parámetros entrenables)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# ============================================================
# ENTRENAMIENTO
# ============================================================

def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        if scaler is not None:
            with torch.cuda.amp.autocast():
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, device):
    """Pérdida (no ponderada), accuracy, AUC y F1-macro en validación."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    probs_list, labels_list = [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        total_loss += loss.item() * images.size(0)
        probs = torch.softmax(logits, dim=1)[:, 1]
        probs_list.append(probs.cpu())
        labels_list.append(labels.cpu())
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    probs = torch.cat(probs_list).numpy()
    labels = torch.cat(labels_list).numpy()
    acc = correct / total
    auc = roc_auc_score(labels, probs)
    preds = (probs >= 0.5).astype(int)
    f1 = f1_score(labels, preds, average="macro")
    return total_loss / total, acc, auc, f1


def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler,
                device, epochs, patience, name, ckpt_dir, scaler=None):
    """
    Bucle de entrenamiento con:
      - Checkpoint del mejor modelo según AUC de validación.
      - Early stopping (paciencia en AUC de validación).
      - Registro completo del histórico para las curvas.
    """
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_auc, best_epoch, best_state = -1.0, 0, None
    history = {
        "epoch": [], "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": [], "val_auc": [], "val_f1": [], "lr": [],
    }

    inicio = time.time()
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler)
        val_loss, val_acc, val_auc, val_f1 = validate(model, val_loader, device)

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        lr = optimizer.param_groups[0]["lr"]
        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_auc"].append(val_auc)
        history["val_f1"].append(val_f1)
        history["lr"].append(lr)

        print(f"  Época {epoch:3d}/{epochs} | loss {train_loss:.4f}/{val_loss:.4f} "
              f"| acc {train_acc:.4f}/{val_acc:.4f} | AUC {val_auc:.4f} | "
              f"F1 {val_f1:.4f} | lr {lr:.2e}")

        if val_auc > best_auc:
            best_auc, best_epoch = val_auc, epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            torch.save(model.state_dict(), ckpt_dir / f"{name}_best.pt")
            print(f"    -> nuevo mejor modelo (AUC {best_auc:.4f})")

        if epoch - best_epoch >= patience:
            print(f"  Early stopping: sin mejora en {patience} épocas.")
            break

    model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch
    history["best_val_auc"] = best_auc
    history["train_time_s"] = round(time.time() - inicio, 1)
    return model, history


# ============================================================
# EVALUACIÓN
# ============================================================

@torch.no_grad()
def evaluate_test(model, loader, device) -> dict:
    """Evalúa sobre test y devuelve métricas completas + arrays para gráficos."""
    model.eval()
    probs_list, labels_list = [], []
    for images, labels in loader:
        images = images.to(device)
        logits = model(images)
        probs = torch.softmax(logits, dim=1)[:, 1]
        probs_list.append(probs.cpu())
        labels_list.append(labels)

    probs = torch.cat(probs_list).numpy()
    labels = torch.cat(labels_list).numpy()
    preds = (probs >= 0.5).astype(int)

    prec, rec, f1, _ = precision_recall_fscore_support(
        labels, preds, labels=[0, 1], zero_division=0)
    auc = roc_auc_score(labels, probs)
    fpr, tpr, _ = roc_curve(labels, probs)
    cm = confusion_matrix(labels, preds, labels=[0, 1])

    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "auc": float(auc),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
        "precision": [float(x) for x in prec],
        "recall": [float(x) for x in rec],
        "f1": [float(x) for x in f1],
        "confusion_matrix": cm.tolist(),
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
    }


# ============================================================
# VISUALIZACIÓN
# ============================================================

def plot_class_distribution(counts, save_path):
    """Gráfico de barras: nº de imágenes por clase y partición."""
    splits = list(counts.keys())
    classes = list(counts[splits[0]].keys())
    x = np.arange(len(splits))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, cls in enumerate(classes):
        vals = [counts[s][cls] for s in splits]
        bars = ax.bar(x + i * width, vals, width, label=cls)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 5, str(v),
                    ha="center", fontsize=8)
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(splits)
    ax.set_ylabel("Nº de imágenes")
    ax.set_title("Distribución de clases por partición")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_sample_grid(paths_by_class, classes, title, save_path, n_per_class=4):
    """Cuadrícula con imágenes de ejemplo de cada clase."""
    n_classes = len(classes)
    fig, axes = plt.subplots(n_classes, n_per_class,
                             figsize=(3 * n_per_class, 3 * n_classes))
    if n_classes == 1:
        axes = axes[None, :]
    for r, cls in enumerate(classes):
        for c in range(n_per_class):
            p = paths_by_class[cls][c]
            axes[r, c].imshow(Image.open(p).convert("RGB"))
            axes[r, c].axis("off")
            if c == 0:
                axes[r, c].set_ylabel(cls, fontsize=10)
    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_augmentation_demo(img_path, aug_transform, save_path, n=6):
    """Muestra la imagen original y `n-1` versiones aumentadas."""
    img = Image.open(img_path).convert("RGB")
    fig, axes = plt.subplots(1, n, figsize=(3 * n, 3))
    axes[0].imshow(img)
    axes[0].set_title("Original", fontsize=9)
    axes[0].axis("off")
    for i in range(1, n):
        t = aug_transform(img)
        axes[i].imshow(t.permute(1, 2, 0).numpy())
        axes[i].set_title(f"Aum. {i}", fontsize=9)
        axes[i].axis("off")
    fig.suptitle("Aumentación de datos (solo entrenamiento)", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(history, title, save_path):
    """Curvas de pérdida, accuracy y AUC/F1 de validación."""
    epochs = history["epoch"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="val")
    axes[0].set_title("Pérdida")
    axes[0].set_xlabel("Época")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], label="train")
    axes[1].plot(epochs, history["val_acc"], label="val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Época")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, history["val_auc"], label="AUC val", marker="o")
    axes[2].plot(epochs, history["val_f1"], label="F1 val", marker="s")
    axes[2].set_title("AUC / F1 de validación")
    axes[2].set_xlabel("Época")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(cm, classes, title, save_path):
    """Matriz de confusión."""
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(len(classes)), yticks=np.arange(len(classes)),
           xticklabels=classes, yticklabels=classes,
           ylabel="Real", xlabel="Predicho", title=title)
    thresh = cm.max() / 2
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=16,
                    color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_roc_multi(roc_list, save_path):
    """Curvas ROC de varios modelos superpuestas. roc_list = [(name, fpr, tpr, auc)]."""
    fig, ax = plt.subplots(figsize=(6, 6))
    for name, fpr, tpr, auc in roc_list:
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("Tasa de falsos positivos")
    ax.set_ylabel("Tasa de verdaderos positivos")
    ax.set_title("Curvas ROC en test")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_metric_bars(rows, save_path):
    """Comparación de métricas (accuracy, AUC, F1) entre modelos.

    rows = [(nombre, accuracy, auc, macro_f1), ...]
    """
    names = [r[0] for r in rows]
    acc = [r[1] for r in rows]
    auc = [r[2] for r in rows]
    f1 = [r[3] for r in rows]

    x = np.arange(len(names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width, acc, width, label="Accuracy")
    ax.bar(x, auc, width, label="AUC")
    ax.bar(x + width, f1, width, label="F1-macro")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15)
    ax.set_ylabel("Valor")
    ax.set_title("Comparación de modelos en test")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    for i in range(len(names)):
        for j, v in enumerate([acc[i], auc[i], f1[i]]):
            ax.text(x[i] + (j - 1) * width, v + 0.01, f"{v:.3f}",
                    ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
