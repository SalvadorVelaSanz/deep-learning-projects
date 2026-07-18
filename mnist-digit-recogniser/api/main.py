
# deactivate  & "C:\Users\Salvador\Desktop\IA Y BIG DATA\python\PROGRAMACION\.venv-tf313\Scripts\Activate.ps1"

# cd PRACTICA4_REDES

# uvicorn main:app --reload


# Path: construye rutas de archivo independientes del sistema operativo.
# Imprescindible para que el código funcione igual en Windows, Linux y Mac.
from pathlib import Path

# cv2 (OpenCV): librería de visión por computador. Aquí la usamos para:
#   1. Decodificar los bytes de la imagen subida → array NumPy
#   2. Convertirla a escala de grises (un solo canal, como MNIST)
#   3. Redimensionarla a 28×28 píxeles (el tamaño con el que se entrenó)
import cv2

# numpy: para manipular arrays numéricos. Las imágenes son arrays 2D de píxeles
# y los modelos Keras trabajan siempre con arrays NumPy.
import numpy as np

# FastAPI y sus utilidades:
#   - FastAPI: clase principal de la aplicación.
#   - File + UploadFile: permiten recibir archivos subidos por el usuario (POST).
#   - HTTPException: para devolver errores HTTP con código y mensaje claros.
from fastapi import FastAPI, File, HTTPException, UploadFile

# CORSMiddleware: permite que navegadores de otros dominios (o un HTML local)
# puedan llamar a esta API sin que el navegador bloquee la petición.
from fastapi.middleware.cors import CORSMiddleware

# load_model: carga un modelo Keras guardado en disco. Funciona con .keras y .h5.
from tensorflow.keras.models import load_model


# CARGA DEL MODELO AL ARRANCAR EL SERVIDOR

# BASE_DIR: carpeta absoluta donde está este main.py, calculada en tiempo de
# ejecución. Así las rutas funcionan sin importar desde dónde lancemos uvicorn.
BASE_DIR = Path(__file__).resolve().parent

# Ruta al modelo entrenado. El operador / en Path une partes de forma segura.
MODEL_PATH = BASE_DIR / "modelo_mnist.keras"

# Cargamos el modelo UNA sola vez al inicio. Es costoso cargarlo (~cientos de ms)
# así que no lo hacemos dentro de cada petición, sino aquí, a nivel de módulo.
# Nota: en esta práctica NO hay scaler porque la normalización de imágenes es
# directa (dividir entre 255) y no requiere parámetros ajustados al dataset.
model = load_model(MODEL_PATH)


# CREACIÓN DE LA APLICACIÓN FASTAPI

# Instanciamos la app. Título y versión aparecen en /docs (Swagger UI).
app = FastAPI(title="API MNIST", version="1.0")

# CORS: permite que formularios HTML locales (file://) o frontends en otros
# dominios puedan hacer peticiones a esta API sin ser bloqueados por el navegador.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # Acepta peticiones de cualquier URL
    allow_credentials=True,    # Permite cookies / cabeceras de autenticación
    allow_methods=["*"],       # Acepta GET, POST, etc.
    allow_headers=["*"],       # Acepta cualquier cabecera HTTP
)


# FUNCIÓN AUXILIAR: PREPARACIÓN DE LA IMAGEN


def preparar_imagen(image_bytes: bytes) -> np.ndarray:
    """
    Transforma los bytes crudos de cualquier imagen (PNG, JPG, BMP...) en el
    array NumPy que el modelo MNIST espera: forma (1, 784), tipo float32,
    valores normalizados en el rango [0.0, 1.0].

    Se aplican exactamente los mismos pasos que durante el entrenamiento para
    que los píxeles que recibe el modelo tengan la misma distribución que vio
    cuando aprendió.

    Parámetros:
        image_bytes: contenido binario del archivo de imagen subido.

    Retorna:
        Array de forma (1, 784) listo para pasar a model.predict().

    Lanza:
        ValueError si los bytes no corresponden a una imagen válida.
    """

    # bytes → array NumPy de uint8

    # np.frombuffer convierte el buffer de bytes en un vector plano de enteros.
    # Lo necesitamos así para que cv2.imdecode pueda interpretarlo como imagen.
    np_buffer = np.frombuffer(image_bytes, dtype=np.uint8)

    # decodificar y convertir a escala de grises en un solo paso.
    
    # cv2.IMREAD_GRAYSCALE descarta los canales de color (R, G, B) y devuelve
    # un array 2D (alto × ancho) con valores 0-255.
    # MNIST usa imágenes en gris; darle color confundiría al modelo.
    image_gray = cv2.imdecode(np_buffer, cv2.IMREAD_GRAYSCALE)

    # Si imdecode devuelve None, los bytes no eran una imagen reconocible.
    if image_gray is None:
        raise ValueError("No se pudo decodificar la imagen")

    # redimensionar a 28×28 píxeles.

    # MNIST trabaja con imágenes de exactamente 28×28. Si la imagen subida es
    # más grande o pequeña, hay que escalarla. INTER_AREA es el mejor algoritmo
    # para reducir tamaño (preserva mejor la forma de los dígitos).
    image_resized = cv2.resize(image_gray, (28, 28), interpolation=cv2.INTER_AREA)

    # aseguramos que los valores estén en el rango válido 0-255.
    
    # np.clip recorta cualquier valor fuera del rango (puede ocurrir tras
    # algunas operaciones de imagen). Luego lo convertimos a uint8 (entero 8 bit).
    image_8bit = np.clip(image_resized, 0, 255).astype(np.uint8)

    # normalizar al rango [0.0, 1.0] diviendo entre 255.
    # Las redes neuronales convergen mejor cuando las entradas son pequeñas
    # (valores entre 0 y 1 en lugar de 0 a 255). Esta es la normalización
    # estándar para imágenes y la misma que se usó al entrenar.
    image_norm = image_8bit.astype(np.float32) / 255.0

    # Aplanar y añadir la dimensión de "batch" al principio.
    # El modelo usa capas Dense que esperan un VECTOR 1D por muestra:
    #   (N, 784) para 28×28  ó  (N, 400) para 20×20.
    # Usamos el input_shape del modelo para adaptarnos automáticamente,
    # igual que hicimos en el notebook con reshape(-1, 784).
    n_inputs = model.input_shape[-1]          # 784 si 28×28, 400 si 20×20
    return image_norm.reshape(1, n_inputs)


# FUNCIÓN AUXILIAR: INFERENCIA

def predecir_desde_bytes(image_bytes: bytes) -> dict:
    """
    Recibe los bytes de la imagen, la prepara y ejecuta la predicción.

    El modelo MNIST es una red de CLASIFICACIÓN con 10 neuronas de salida
    (una por dígito 0-9). Cada neurona produce una probabilidad (gracias al
    softmax final), y la clase ganadora es la de mayor probabilidad.

    Retorna un diccionario con el dígito predicho y la confianza (probabilidad
    de la clase ganadora, entre 0.0 y 1.0).
    """

    # Preparamos la imagen con los mismos pasos del entrenamiento
    x = preparar_imagen(image_bytes)

    # Ejecutamos la red neuronal. pred es un array de 10 probabilidades:
    # [P(0), P(1), P(2), ..., P(9)], que suman aproximadamente 1.0.
    # .flatten() convierte el resultado de forma (1, 10) a un vector de 10.
    pred = model.predict(x, verbose=0).flatten()

    # np.argmax devuelve el índice del valor más alto, que coincide con el
    # dígito predicho (índice 0 → dígito 0, índice 7 → dígito 7, etc.).
    digito = int(np.argmax(pred))

    # La confianza es la probabilidad asignada a la clase ganadora.
    # Un valor cercano a 1.0 indica que el modelo está muy seguro.
    confianza = float(pred[digito])

    return {
        "digito_predicho": digito,
        "confianza": round(confianza, 4),           # 4 decimales son suficientes
        "formato_entrada_modelo": "(1, 784), float32 normalizado [0,1]",
    }


# ENDPOINT RAÍZ  —  GET /

@app.get("/")
def root():
    """
    Ruta de bienvenida para comprobar que la API está levantada y funcionando.
    """
    return {
        "message": "API de Prediccion de Digitos MNIST funcionando",
        "endpoints": ["/predecir (POST)"],
    }


# ENDPOINT DE PREDICCIÓN  —  POST /predecir

@app.post("/predecir")
async def predecir_post(file: UploadFile = File(...)):
    """
    Recibe una imagen como archivo adjunto (multipart/form-data) y devuelve
    el dígito que aparece en ella junto con la confianza del modelo.

    Por qué POST y no GET:
        GET transmite los datos en la URL (query string), lo que no es viable
        para archivos binarios. POST permite enviar el archivo en el cuerpo
        de la petición, que es lo correcto para imágenes.

    Por qué async:
        La lectura del archivo es una operación de I/O (entrada/salida). Usar
        async + await permite a FastAPI atender otras peticiones mientras espera
        a que el archivo termine de subirse, en lugar de bloquear el servidor.

    Parámetros:
        file: archivo de imagen subido por el cliente (PNG, JPG, etc.).

    Retorna:
        JSON con el dígito predicho, la confianza y el nombre del archivo.
    """

    # Validamos que el archivo sea una imagen antes de procesarlo.
    # content_type contiene el tipo MIME, por ejemplo "image/png" o "image/jpeg".
    # Si no empieza por "image/" rechazamos con un 400 Bad Request claro.
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Debes subir un archivo de imagen")

    # Leemos todos los bytes del archivo de forma asíncrona.
    # await suspende esta función hasta que la lectura termine, sin bloquear
    # el event loop de FastAPI (que puede seguir procesando otras peticiones).
    image_bytes = await file.read()

    # Comprobamos que el archivo no esté vacío (podría ocurrir si la subida
    # falló a mitad o el usuario envió un archivo de 0 bytes).
    if not image_bytes:
        raise HTTPException(status_code=400, detail="La imagen esta vacia")

    # Intentamos preparar la imagen y predecir. Si preparar_imagen lanza un
    # ValueError (imagen corrupta o formato no reconocido), lo convertimos en
    # un 400 con el mensaje descriptivo del error original.
    try:
        result = predecir_desde_bytes(image_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Devolvemos la respuesta combinando los campos de result con datos extra.
    # El operador **result "desempaqueta" el diccionario, equivale a escribir
    # cada clave de result como un campo más del JSON de respuesta.
    return {
        "metodo": "POST",
        "filename": file.filename,   # Nombre original del archivo subido
        **result,                    # digito_predicho, confianza, formato_entrada_modelo
    }




