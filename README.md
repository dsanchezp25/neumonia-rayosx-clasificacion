# Clasificación de neumonía en radiografías de tórax

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6-EE4C2C?logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-2EA44F)

</div>

Clasificación binaria de radiografías de tórax (**NORMAL** vs **NEUMONÍA**)
mediante aprendizaje profundo. El proyecto compara una **CNN entrenada desde
cero** con **transfer learning y fine-tuning** sobre backbones preentrenados en
ImageNet (**DenseNet121** y **ResNet50**), y analiza el efecto de cada estrategia.

## Índice

1. [Motivación](#motivación)
2. [Resultados clave](#resultados-clave)
3. [Arquitectura](#arquitectura)
4. [Estructura del proyecto](#estructura-del-proyecto)
5. [Instalación](#instalación)
6. [Uso](#uso)
7. [Dataset](#dataset)
8. [Resultados](#resultados)
9. [Reproducibilidad](#reproducibilidad)
10. [Licencia](#licencia)

## Motivación

La neumonía es una de las principales causas de muerte infantil evitable. Su
diagnóstico depende de que un radiólogo lea una radiografía de tórax, un proceso
subjetivo, con variabilidad entre profesionales y carga asistencial. Este
proyecto entrena un clasificador automático como herramienta de **apoyo al
diagnóstico** y de **triaje** (priorizar los casos urgentes).

## Resultados clave

Evaluación sobre el conjunto de test (624 radiografías, **pacientes
independientes**):

| Modelo | Accuracy | AUC | F1-macro | Recall NORMAL | Recall NEUMONÍA |
|---|---|---|---|---|---|
| CNN desde cero | 0.798 | 0.931 | 0.748 | 0.470 | 0.995 |
| **DenseNet121 (congelado)** | **0.841** | 0.944 | **0.813** | 0.603 | 0.985 |
| DenseNet121 (fine-tuning) | 0.780 | 0.977 | 0.719 | 0.419 | 0.997 |
| ResNet50 (congelado) | 0.798 | 0.931 | 0.751 | 0.483 | 0.987 |
| ResNet50 (fine-tuning) | 0.832 | **0.981** | 0.796 | 0.551 | 1.000 |

Conclusiones principales:

- El **transfer learning supera claramente** a la CNN desde cero (+4,3 pts de
  accuracy y +6,5 de F1).
- El **fine-tuning maximiza el AUC** (0,98) pero baja el accuracy con umbral fijo
  0,5: con clases desbalanceadas, el umbral óptimo deja de ser 0,5.
- Todos los modelos tienen **recall alto en NEUMONÍA** y más bajo en NORMAL
  (falsos positivos): pecan de precavidos, lo clínicamente deseable en un
  *screening*.

## Arquitectura

- **Baseline** — CNN de 5 bloques `Conv → BatchNorm → ReLU → MaxPool` + cabeza
  densa con *dropout* (~1,6 M de parámetros).
- **Transfer learning** — DenseNet121 (~7 M) y ResNet50 (~23,5 M) preentrenados
  en ImageNet, en dos fases:
  1. *Feature extractor*: backbone congelado + cabeza nueva (solo se entrena la cabeza).
  2. *Fine-tuning*: backbone descongelado, reentrenado con tasa de aprendizaje baja (1e-4).

## Estructura del proyecto

```
.
├── src/                       # biblioteca reutilizable
│   ├── config.py              # hiperparámetros y rutas (un solo sitio)
│   └── common.py              # modelos, entrenamiento, evaluación, gráficos
├── scripts/                   # pipeline de ejecución (00 → 06)
│   ├── 00_descargar_dataset.py
│   ├── 01_explorar_dataset.py
│   ├── 02_preparar_datos.py
│   ├── 03_entrenar_baseline.py
│   ├── 04_entrenar_transfer.py
│   ├── 05_evaluar_comparar.py
│   └── 06_demo_gradcam.py
├── docs/
│   ├── NOTAS_EJECUCION.md     # incidencias y reproducibilidad
│   └── figures/               # figuras de resultados
├── README.md
├── requirements.txt
└── LICENSE
```

## Instalación

```bash
# 1) Entorno virtual
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# 2) PyTorch con CUDA (ajusta el índice a tu versión de CUDA)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 3) Resto de dependencias
pip install -r requirements.txt
```

Verifica que CUDA es visible:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Uso

```bash
python scripts/00_descargar_dataset.py          # descarga el dataset (Hugging Face)
python scripts/01_explorar_dataset.py           # explora y cuenta el dataset
python scripts/02_preparar_datos.py             # split estratificado + pesos de clase
python scripts/03_entrenar_baseline.py          # CNN desde cero
python scripts/04_entrenar_transfer.py --backbones densenet121 resnet50
python scripts/05_evaluar_comparar.py           # evaluación en test + comparación
python scripts/06_demo_gradcam.py               # demo de inferencia + Grad-CAM
```

Los resultados (figuras, métricas y pesos) se guardan en `resultados/` y
`modelos/` (carpetas no versionadas).

## Dataset

**Chest X-Ray Images (Pneumonia)** — Kermany et al., *Cell*, 2018.

- 5.856 radiografías pediátricas (JPEG), 2 clases.
- Desbalance ~3:1 (más neumonías).
- Cribado de calidad por dos radiólogos expertos.
- Descarga: espejo de [Hugging Face](https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia)
  (`hf-vision/chest-xray-pneumonia`), sin necesidad de cuenta.

El `val` oficial (16 imágenes) es insuficiente, por lo que se recombinan `train`+
`val` en una división **estratificada 80/20**, dejando el test intacto (624).

## Resultados

![Curvas ROC](docs/figures/roc_curves.png)

![Comparación de métricas](docs/figures/metrics_comparison.png)

![Grad-CAM](docs/figures/gradcam_demo.png)

## Reproducibilidad

- Semilla fija (42) en Python, NumPy y PyTorch, con `cudnn.deterministic`.
- Hiperparámetros centralizados en `src/config.py`.
- Dependencias en `requirements.txt`.
- Incidencias y decisiones documentadas en `docs/NOTAS_EJECUCION.md`.

## Licencia

MIT — ver [LICENSE](LICENSE).
