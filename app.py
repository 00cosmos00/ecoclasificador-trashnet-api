import io
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

# Archivo del modelo optimizado con cuantización dinámica INT8
MODELO = "trashnet_cnn_int8.onnx"

# Categorías en el mismo orden exacto del entrenamiento (TrashNet - 6 clases)
CLASES_EN = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
CLASES_ES = ["Cartón", "Vidrio", "Metal", "Papel", "Plástico", "Otros residuos"]

# Guía práctica para usuarios no técnicos en Puntos Limpios Municipales o Campus Educativos
GUIA_RECICLAJE = {
    "Cartón": {
        "contenedor": "Contenedor Azul — Papel y Cartón",
        "instruccion": "Desarmar y aplastar la caja, retirar cintas adhesivas gruesas y verificar que no tenga restos de comida o grasa."
    },
    "Vidrio": {
        "contenedor": "Contenedor Verde — Vidrio",
        "instruccion": "Vaciar líquidos, enjuagar ligeramente y retirar tapas plásticas o metálicas antes de depositar."
    },
    "Metal": {
        "contenedor": "Contenedor Gris Claro / Amarillo — Latas y Metales",
        "instruccion": "Enjuagar el envase, escurrir bien y aplastar ligeramente la lata para optimizar el volumen del contenedor."
    },
    "Papel": {
        "contenedor": "Contenedor Azul — Papel y Cartón",
        "instruccion": "Depositar limpio y seco, sin espirales metálicos ni plastificados. No incluir servilletas usadas."
    },
    "Plástico": {
        "contenedor": "Contenedor Amarillo — Envases Plásticos (PET/HDPE)",
        "instruccion": "Vaciar por completo, enjuagar, comprimir la botella o envase y depositar revisando el sello numérico de reciclaje."
    },
    "Otros residuos": {
        "contenedor": "Contenedor Negro / Gris Oscuro — Basura No Reciclable",
        "instruccion": "Residuo mixto, sucio o no valorizable en reciclaje estándar; depositar en basurero general."
    },
}

# Estadísticas RGB calculadas exclusivamente sobre el conjunto de entrenamiento (1.764 imágenes)
MEDIA = np.array([0.6724, 0.6378, 0.6021], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.2043, 0.2062, 0.2289], dtype=np.float32).reshape(3, 1, 1)

# Cargar sesión ONNX Runtime una sola vez al iniciar el servicio (bajo consumo de RAM < 120 MB)
opciones = ort.SessionOptions()
opciones.intra_op_num_threads = 1
sesion = ort.InferenceSession(MODELO, opciones, providers=["CPUExecutionProvider"])

app = FastAPI(
    title="API EcoClasificador TrashNet — Clasificación Inteligente de Residuos",
    description=(
        "API REST construida con FastAPI y ONNX Runtime (INT8) para apoyar la separación de residuos "
        "en puntos limpios municipales y sedes educativas. Desarrollada por Gustavo Olivera, Jorge Navarro y Diego Díaz (INACAP)."
    ),
    version="1.0.0",
)


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z)


@app.get("/")
def inicio():
    return {
        "mensaje": "API EcoClasificador TrashNet activa (v1.0 - Grupo 8: Olivera, Navarro, Díaz). Visita /docs para probar con fotografías reales.",
        "modelo": MODELO,
        "clases": CLASES_ES,
        "endpoints": {"estado": "/health", "prediccion": "/predict", "documentacion": "/docs"},
    }


@app.get("/health")
def health():
    return {"estado": "ok"}


@app.post("/predict")
async def predict(archivo: UploadFile = File(..., description="Fotografía del residuo en formato .jpg o .png")):
    datos = await archivo.read()
    if not datos:
        raise HTTPException(status_code=400, detail="El archivo enviado está vacío.")

    try:
        img = Image.open(io.BytesIO(datos))
        img = img.convert("RGB").resize((128, 128), Image.BILINEAR)
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="El archivo enviado no es una imagen válida (.jpg o .png).")

    # Preprocesamiento idéntico al entrenamiento: escala [0,1], orden NCHW (1, 3, 128, 128) y normalización por canal
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = x.transpose(2, 0, 1)
    x = ((x - MEDIA) / STD)[None, ...]

    logits = sesion.run(None, {"imagen": x})[0][0]
    probs = softmax(logits)
    idx = int(np.argmax(probs))

    categoria = CLASES_ES[idx]
    prob = float(probs[idx])
    guia = GUIA_RECICLAJE[categoria]

    if prob >= 0.75:
        certeza = "Alta confianza — puede depositar directamente en el contenedor indicado."
    elif prob >= 0.50:
        certeza = "Confianza moderada — revise que el objeto esté limpio y sea de un solo material antes de depositar."
    else:
        certeza = "Confianza baja — el objeto es ambiguo o presenta fondo complejo; se recomienda verificación manual."

    detalle_probs = {
        nombre_es: round(float(p) * 100.0, 2)
        for nombre_es, p in zip(CLASES_ES, probs)
    }

    return {
        "clase": categoria,
        "etiqueta_dataset": CLASES_EN[idx],
        "probabilidad": round(prob, 4),
        "confianza_porcentaje": f"{prob * 100.0:.1f}%",
        "contenedor_recomendado": guia["contenedor"],
        "accion_sugerida": guia["instruccion"],
        "nivel_certeza": certeza,
        "probabilidades_por_categoria_pct": detalle_probs,
        "aviso_uso_responsable": (
            "Herramienta de apoyo educativo y operativo para residuos sólidos domiciliarios limpios. "
            "No clasifica residuos peligrosos, electrónicos, químicos ni hospitalarios."
        ),
    }
