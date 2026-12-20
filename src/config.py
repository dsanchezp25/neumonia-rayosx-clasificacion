# ============================================================
# PROYECTO: Clasificación de neumonía en radiografías de tórax
# CONFIGURACIÓN CENTRALIZADA (criterio 08: reproducibilidad)
# ============================================================
#
# Todos los hiperparámetros y rutas del proyecto viven aquí.
# Los scripts 01..06 leen estos valores, de modo que cualquier
# cambio de configuración se hace en un único sitio.

from pathlib import Path

# ------------------------------------------------------------
# DIRECTORIOS
# ------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "chest_xray"          # dataset (NO se versiona)
MODELOS_DIR = BASE_DIR / "modelos"                    # pesos entrenados
RESULTADOS_DIR = BASE_DIR / "resultados"              # figuras y métricas
SPLIT_FILE = BASE_DIR / "data" / "data_splits.json"   # manifiesto de la división

# ------------------------------------------------------------
# DATASET
# ------------------------------------------------------------
# Orden alfabético de torchvision.datasets.ImageFolder.
CLASES = ["NORMAL", "PNEUMONIA"]
NUM_CLASES = len(CLASES)

# Tamaño de entrada a la red (estándar de ImageNet para transfer learning).
IMG_SIZE = 224

# Normalización ImageNet (obligatoria para backbones preentrenados).
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# El "val" oficial tiene solo 16 imágenes, inservible. Re-combinamos
# train+val y reservamos esta fracción (20%) para validación estratificada.
VAL_RATIO = 0.20

# ------------------------------------------------------------
# REPRODUCIBILIDAD
# ------------------------------------------------------------
SEED = 42

# ------------------------------------------------------------
# ENTRENAMIENTO
# ------------------------------------------------------------
BATCH_SIZE = 32
NUM_WORKERS = 0
WEIGHT_DECAY = 1e-4
PATIENCE = 6            # épocas sin mejorar el AUC de validación -> early stopping

# ---- Baseline: CNN desde cero ----
EPOCHS_BASELINE = 40
LR_BASELINE = 1e-3

# ---- Transfer learning: backbone congelado + cabeza nueva ----
EPOCHS_TRANSFER_HEAD = 20
LR_TRANSFER_HEAD = 1e-3

# ---- Fine-tuning: backbone descongelado con LR baja ----
EPOCHS_FINETUNE = 15
LR_FINETUNE = 1e-4

# ---- Scheduler ReduceLROnPlateau ----
LR_FACTOR = 0.5
LR_PATIENCE = 2

# Backbones a comparar en transfer learning.
BACKBONES = ["densenet121", "resnet50"]
BACKBONE_PRINCIPAL = "densenet121"
