# API EcoClasificador TrashNet — Clasificación de Residuos con Deep Learning (ONNX INT8)

Servicio web REST desarrollado con **FastAPI** y **ONNX Runtime** para clasificar fotografías de residuos sólidos domiciliarios en **6 categorías de reciclaje**, entregando recomendaciones prácticas de disposición para vecinos, estudiantes y operarios en puntos limpios.

- **Asignatura:** Machine Learning — Unidad 4 (Evaluación Sumativa 4) · **INACAP**
- **Integrantes:** Gustavo Olivera, Jorge Navarro y Diego Díaz *(Grupo 8)*
- **Docente:** Víctor Marín

---

## 1. Problema que resuelve y usuario objetivo

En puntos limpios municipales y contenedores de reciclaje de campus universitarios, gran parte del material reciclable se contamina porque las personas dudan en segundos dónde depositar un envase (por ejemplo, confundir envases plásticos con vidrio o mezclar residuos no reciclables en el contenedor azul).

Esta API recibe la fotografía de un residuo individual y devuelve en milisegundos:
1. La **categoría del material** (`Cartón`, `Vidrio`, `Metal`, `Papel`, `Plástico` u `Otros residuos`).
2. El **nivel de confianza** del modelo y una alerta cuando requiere revisión visual humana.
3. El **contenedor de color recomendado** y una **instrucción práctica en lenguaje simple** (enjuagar, aplastar, retirar tapa, etc.).

---

## 2. Optimización del modelo (PyTorch FP32 → ONNX INT8)

El modelo parte de la arquitectura CNN de 3 bloques convolucionales (`32 → 64 → 128` filtros sobre imágenes RGB de `128 × 128` píxeles) y clasificador denso (`32.768 → 128 → 6`), entrenada sobre las **2.521 imágenes limpias** del dataset público **TrashNet** (tras auditoría SHA-256).

Para cumplir holgadamente con el límite de **512 MB de RAM** del plan gratuito de **Render** sin instalar PyTorch ni TensorFlow en el servidor, el modelo se exportó a **ONNX** y se aplicó **cuantización dinámica INT8** sobre las capas densas (`MatMul`/`Gemm`), donde reside el **97.82%** de los parámetros:

| Modelo | Tamaño (MB) | Latencia CPU 1 hilo (ms) | Accuracy Test (%) |
|---|---:|---:|---:|
| Base FP32 (PyTorch) | 17.17 MB | 21.42 ms | 64.64% |
| **ONNX INT8 (ONNX Runtime — Desplegado)** | **4.57 MB** | **6.17 ms** | **64.91%** |

---

## 3. Estructura del repositorio

```text
.
├── app.py                    # Servidor FastAPI (/health, /predict, /docs) con ONNX Runtime
├── trashnet_cnn_int8.onnx    # Modelo CNN optimizado y cuantizado a 8 bits (4.57 MB)
├── requirements.txt          # Dependencias livianas de producción (sin PyTorch/TensorFlow)
├── README.md                 # Documentación de uso, entradas, salidas y despliegue
└── .gitignore                # Exclusión de entorno virtual (.venv) y cachés
```

---

## 4. Entrada del modelo y rutas disponibles

- **`GET /health`**: Verifica que el servicio esté activo. Responde `{"estado": "ok"}`.
- **`GET /docs`**: Interfaz interactiva Swagger UI generada automáticamente por FastAPI para subir una fotografía desde el navegador con `Try it out → Choose File → Execute`.
- **`POST /predict`**:
  - **Entrada (`multipart/form-data`)**: Campo llamado `archivo` con una imagen `.jpg`, `.jpeg` o `.png` de un residuo individual (idealmente sobre superficie despejada). Internamente la API convierte la imagen a RGB, la redimensiona a `128 × 128` píxeles y aplica la misma normalización por canal (`MEDIA = [0.6724, 0.6378, 0.6021]`, `STD = [0.2043, 0.2062, 0.2289]`) usada en el entrenamiento.
  - **Salida (`application/json`)**: Categoría en español, probabilidad, contenedor sugerido, instrucción práctica y desglose porcentual en las 6 clases.

### Ejemplo de prueba rápida desde Python / Google Colab

```python
import requests

URL = "https://TU-SERVICIO.onrender.com"  # Reemplazar por la URL pública de Render
print("Estado:", requests.get(URL + "/health", timeout=120).json())

with open("botella_vidrio.jpg", "rb") as f:
    r = requests.post(URL + "/predict", files={"archivo": ("botella_vidrio.jpg", f, "image/jpeg")}, timeout=120)
print(r.status_code, r.json())
```

---

## 5. Ejecución en modo local y despliegue en Render

### Ejecución local
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload
```
Luego abrir `http://127.0.0.1:8000/docs`.

### Configuración en Render (Plan Free)
- **Branch:** `main`
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `uvicorn app:app --host 0.0.0.0 --port $PORT`
- **Environment Variable:** `PYTHON_VERSION` = `3.11.9`

> **Nota sobre invernación en Render Free:** Tras 15 minutos de inactividad, Render suspende el contenedor gratuito. La primera petición puede tardar ~50–60 segundos en despertar (*cold start*); las siguientes responden en milisegundos.

---

## 6. Datos y uso responsable

Este proyecto utiliza exclusivamente el dataset académico abierto **TrashNet** (Gary Thung & Mindy Yang, Stanford University), sin datos personales ni fotografías de terceros. La API constituye una herramienta de apoyo orientativo para residuos sólidos domiciliarios limpios y **no reemplaza protocolos especializados** para residuos peligrosos, químicos, electrónicos o sanitarios.
