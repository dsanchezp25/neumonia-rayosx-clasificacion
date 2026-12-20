# NOTAS DE EJECUCIÓN — Proyecto Neumonía Rayos X

> Registro detallado del entorno, la ejecución del pipeline y las incidencias
> encontradas. Complementa a `RESUMEN.md` (que contiene los resultados finales).

---

## 1. Entorno

| Campo | Valor |
|-------|-------|
| GPU | NVIDIA GeForce RTX 4060 Ti (8 GB VRAM) |
| Driver NVIDIA | 610.88 (CUDA UMD 13.3) |
| PyTorch | 2.6.0+cu124 |
| torchvision | 0.21.0+cu124 |
| CUDA (PyTorch) | 12.4 |
| Python | 3.12.7 (venv) |
| SO | Windows (win32) |

Verificación de CUDA:

```
torch 2.6.0+cu124
cuda_available True
device NVIDIA GeForce RTX 4060 Ti
cuda_version 12.4
```

---

## 2. INCIDENCIA 1 — Ruta demasiado larga (Windows MAX_PATH = 260)

**Síntoma:** al importar `torch` salía:

```
FileNotFoundError: [WinError 206] El nombre del archivo o la extensión es demasiado largo.
Error loading "...\.venv\Lib\site-packages\torch\lib\cudnn_engines_precompiled64_9.dll"
```

**Causa raíz:** la carpeta del proyecto está en OneDrive con una ruta muy larga.
Longitudes medidas:

| Ruta | Longitud |
|------|----------|
| Carpeta base del proyecto (OneDrive) | **186** caracteres |
| DLL de CUDA (`torch\lib\cudnn_engines_precompiled64_9.dll`) | **254** caracteres |
| Imagen del dataset (`test\PNEUMONIA\person1000_bacteria_2931.jpeg`) | **~247** caracteres |

Windows limita las rutas a **260 caracteres (MAX_PATH)**. Con la base a 186
caracteres, cualquier archivo con un nombre mediano rompe el límite.

**Solución aplicada:** trabajar desde una ruta corta aprobada:

```
C:\Users\DaniS\AppData\Local\Temp\opencode\Proyecto_Neumonia_RayosX   (67 caracteres)
```

- Se copiaron los archivos fuente del proyecto a esa ruta.
- Se movió el entorno virtual (`venv`) a esa ruta.
- **Al finalizar hay que copiar `resultados/`, `modelos/`, `data/data_splits.json`
  y `RESUMEN.md` de vuelta a la carpeta de OneDrive.**

**Alternativa no usada:** habilitar `LongPathsEnabled` en el registro de Windows
(requiere privilegios de administrador y posible reinicio).

---

## 3. INCIDENCIA 2 — Movimiento parcial del venv

Al mover `.venv` desde OneDrive a la ruta corta, `Move-Item` no pudo borrar
algunos directorios `__pycache__` del origen (permiso denegado por OneDrive).
El venv quedó **funcional** en el destino (verificado: importa `torch` y ve CUDA),
pero quedaron restos de `__pycache__` en la carpeta de OneDrive.

**Acción:** sin impacto en el entrenamiento. Se recomienda borrar la carpeta
`.venv` residual de OneDrive manualmente (no se versiona, está en `.gitignore`).

---

## 4. INCIDENCIA 3 — DataLoader colgado con `num_workers=4`

**Síntoma:** en el script `04`, tras descargar los pesos de DenseNet121, el
entrenamiento se quedó **colgado ~12 minutos** (la época 1 tardó ~10 min).
La GPU estaba al 1–7% (inactiva) y aparecían procesos `python.exe` adicionales
(workers de `multiprocessing` spawn).

**Causa:** el `DataLoader` con `num_workers=4` en Windows usa el método *spawn*,
que recrea procesos worker por época y puede quedarse bloqueado.

**Solución aplicada (recomendada en README, sección 9):** poner

```python
NUM_WORKERS = 0   # en config.py
```

**Resultado tras el cambio:** la época 1 pasó de ~10 min a **~75–90 s**, con
picos de uso de GPU visibles (patrón normal de carga de datos en el proceso
principal). El script `03` (baseline) sí había funcionado con `num_workers=4`,
por lo que el fallo era intermitente; `num_workers=0` es la opción robusta.

---

## 5. INCIDENCIA 4 — Bug de Grad-CAM en DenseNet121 (script 06)

**Síntoma:** `06_demo_gradcam.py` lanzaba:

```
RuntimeError: Output 0 of BackwardHookFunctionBackward is a view and is being
modified inplace. This view was created inside a custom Function ...
```

**Causa:** el `gradcam()` original usaba `register_full_backward_hook` sobre
`model.features.norm5`. En DenseNet121, la salida de `norm5` se pasa a un ReLU
con `inplace=True`, y el backward hook entra en conflicto con esa operación
in-place (el gradiente capturado es una vista que se modifica in-place).

**Solución aplicada:** sustituir el backward hook por `torch.autograd.grad`
calculado sobre la activación capturada con un forward hook (guardando un
snapshot `o.detach().clone()` para el heatmap). Es la forma estándar de evitar
este error y funciona igual para ResNet50.

---

## 6. Desviaciones respecto al plan (README)

| Punto | README | Real | Motivo |
|-------|--------|------|--------|
| Python | 3.10 o 3.11 | **3.12.7** | Ya estaba instalado (vía launcher `py`); compatible con PyTorch 2.6+cu124 |
| `num_workers` | 4 | **0** | Estabilidad en Windows (ver incidencia 3) |
| Ruta de trabajo | carpeta OneDrive | ruta corta en Temp | Límite MAX_PATH de Windows (ver incidencia 1) |

El resto del pipeline se ejecutó **sin desviaciones**.

---

## 7. Cronología de la ejecución

1. Creación del `venv` (Python 3.12.7) e instalación de PyTorch cu124 + dependencias.
2. Detección y resolución de `MAX_PATH` (trabajo desde ruta corta).
3. `00_descargar_dataset.py` — dataset descargado desde Hugging Face (conteos exactos).
4. `01_explorar_dataset.py` — figuras de distribución y muestras.
5. `02_preparar_datos.py` — split estratificado 80/20 + pesos de clase.
6. `03_entrenar_baseline.py` — CNN desde cero (AUC val 0.9950, ~28 min).
7. `04_entrenar_transfer.py` — DenseNet121 + ResNet50 (2 fases cada uno).
8. `05_evaluar_comparar.py` — evaluación en test + comparación.
9. `06_demo_gradcam.py` — demo de inferencia + Grad-CAM.
10. Rellenado de `RESUMEN.md` y copia de resultados a OneDrive.

---

## 8. División real del dataset (tras re-split)

| Partición | NORMAL | PNEUMONIA | Total |
|-----------|--------|-----------|-------|
| train     | 1079   | 3106      | 4185  |
| val       | 270    | 777       | 1047  |
| test      | 234    | 390       | 624   |

Pesos de clase (sobre train): NORMAL `1.9393`, PNEUMONIA `0.6737`.
