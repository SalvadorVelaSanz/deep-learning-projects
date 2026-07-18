
# deactivate; & "C:\Users\Salvador\Desktop\IA Y BIG DATA\python\PROGRAMACION\.venv-tf313\Scripts\Activate.ps1"
# cd PRACTICA3_REDES

# uvicorn main:app --reload



# Path nos permite construir rutas de archivo de forma independiente al sistema
# operativo (Windows usa \, Linux usa /). Así el código funciona en cualquier
# máquina sin tener que cambiar rutas a mano.
from pathlib import Path

# joblib: librería para cargar/guardar objetos Python serializados. Aquí la
# usamos para cargar el scaler (normalizador) que se guardó durante el entreno.
import joblib


import numpy as np

# FastAPI: framework web ligero para construir APIs en Python.
#   - FastAPI: la clase principal que representa nuestra aplicación.
#   - HTTPException: permite devolver errores HTTP con código y mensaje.
#   - Query: declara parámetros de query string con validaciones automáticas
#            (por ejemplo, ge=0 significa "greater or equal to 0").
from fastapi import FastAPI, HTTPException, Query

# CORSMiddleware: política de seguridad del navegador (CORS = Cross-Origin
# Resource Sharing). Sin esto, si abres un HTML local (file://) e intentas
# llamar a esta API, el navegador bloquea la petición. El middleware la permite.
from fastapi.middleware.cors import CORSMiddleware

# load_model: función de Keras (TensorFlow) para cargar modelos guardados en
# disco. 
from tensorflow.keras.models import load_model


# CARGA DEL MODELO Y DEL SCALER AL ARRANCAR EL SERVIDOR

# BASE_DIR: directorio absoluto donde vive este archivo main.py.
# __file__ es la ruta del script actual; .resolve() la convierte en absoluta;
# .parent sube un nivel para quedarnos con la carpeta (no el fichero).
# Esto es importante para que las rutas funcionen independientemente de desde
# dónde lances el servidor (uvicorn puede ejecutarse desde otra carpeta).
BASE_DIR = Path(__file__).resolve().parent

# Ruta completa al modelo entrenado. El operador / en Path concatena segmentos
# de ruta de forma segura (equivale a os.path.join, pero más legible).
MODEL_PATH = BASE_DIR / "modelo_vinos.keras"

# Ruta completa al scaler guardado con joblib durante el entrenamiento.
# El scaler guarda los parámetros de normalización (media y desv. estándar)
# para que en inferencia apliquemos exactamente la misma transformación.
SCALER_PATH = BASE_DIR / "scaler_vinos.pkl"

# Cargamos el modelo en memoria UNA sola vez al iniciar la API.
# Hacerlo aquí (a nivel de módulo) es más eficiente que cargarlo en cada
# petición, ya que cargar una red neuronal desde disco es costoso (~100ms).
model = load_model(MODEL_PATH)

# Cargamos el scaler igualmente al inicio.
# Contiene la media y varianza de cada feature calculadas sobre el conjunto
# de entrenamiento, necesarias para normalizar nuevas entradas.
scaler = joblib.load(SCALER_PATH)


# DEFINICIÓN DE FEATURES Y RANGOS DE VALIDACIÓN

# Lista con los nombres de las 11 características del vino EN EL MISMO ORDEN
# en que se entrenó la red neuronal. El orden importa: si se cambia, el modelo
# recibe las columnas equivocadas y las predicciones serán incorrectas.
FEATURE_NAMES = [
    "fixed_acidity",        # Acidez fija (g/dm³)
    "volatile_acidity",     # Acidez volátil — exceso produce sabor a vinagre
    "citric_acid",          # Ácido cítrico — aporta frescura
    "residual_sugar",       # Azúcar residual tras la fermentación
    "chlorides",            # Contenido de sal
    "free_sulfur_dioxide",  # SO₂ libre — conservante
    "total_sulfur_dioxide", # SO₂ total (libre + combinado)
    "density",              # Densidad del vino (g/cm³)
    "pH",                   # Acidez global (menor = más ácido)
    "sulphates",            # Sulfatos — contribuyen al SO₂
    "alcohol",              # Grado alcohólico (% vol.)
]

# Rangos mínimo y máximo observados en el dataset winequality-red.
# Se usan para validar que los valores enviados por el usuario sean coherentes
# con los datos con los que se entrenó el modelo. Si un valor está muy fuera
# del rango de entrenamiento, la predicción sería una extrapolación poco fiable
# y lo mejor es avisar al usuario antes de ejecutar el modelo.
RANGES = {
    "fixed_acidity":        (4.6,   15.9),
    "volatile_acidity":     (0.12,  1.58),
    "citric_acid":          (0.0,   1.0),
    "residual_sugar":       (0.9,   15.5),
    "chlorides":            (0.012, 0.611),
    "free_sulfur_dioxide":  (1.0,   72.0),
    "total_sulfur_dioxide": (6.0,   289.0),
    "density":              (0.9901,1.0037),
    "pH":                   (2.74,  4.01),
    "sulphates":            (0.33,  2.0),
    "alcohol":              (8.4,   14.9),
}


# CREACIÓN DE LA APLICACIÓN FASTAPI

# Instanciamos la app. El título y la versión aparecen en la documentación
# automática que FastAPI genera en /docs (Swagger UI) y /redoc.
app = FastAPI(title="API Vinos", version="1.0")

# Configuramos el middleware CORS para que cualquier origen (navegador, frontend,
# Postman...) pueda hacer peticiones a esta API.

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],      # Acepta peticiones de cualquier URL
    allow_credentials=True,   # Permite enviar cookies/auth headers
    allow_methods=["*"],      # Acepta GET, POST, PUT, DELETE, etc.
    allow_headers=["*"],      # Acepta cualquier cabecera HTTP
)


# ENDPOINT RAÍZ  —  GET /

@app.get("/")
def root():
    """
    Ruta de bienvenida. Sirve para comprobar rápidamente que la API está
    levantada y responde. También lista los endpoints disponibles.
    """
    return {
        "message": "API de Prediccion de Calidad de Vinos funcionando",
        # Le decimos al usuario qué rutas puede explorar
        "endpoints": ["/predecir"],
    }


# ENDPOINT DE PREDICCIÓN  —  GET /predecir


@app.get("/predecir")
def predecir(
    # Cada parámetro se lee del query string de la URL, por ejemplo:
    #   /predecir?fixed_acidity=7.4&volatile_acidity=0.7&...
    #
    # Query(...) significa que el parámetro es OBLIGATORIO (los ... indican
    # que no tiene valor por defecto). ge=0 valida que el valor sea >= 0,
    # rechazando negativos con un error 422 automático antes de entrar al cuerpo
    # de la función.
    fixed_acidity:        float = Query(..., ge=0),
    volatile_acidity:     float = Query(..., ge=0),
    citric_acid:          float = Query(..., ge=0),
    residual_sugar:       float = Query(..., ge=0),
    chlorides:            float = Query(..., ge=0),
    free_sulfur_dioxide:  float = Query(..., ge=0),
    total_sulfur_dioxide: float = Query(..., ge=0),
    density:              float = Query(..., ge=0),
    pH:                   float = Query(..., ge=0),
    sulphates:            float = Query(..., ge=0),
    alcohol:              float = Query(..., ge=0),
):
    """
    Recibe las 11 características físico-químicas del vino como query params
    y devuelve la calidad predicha por la red neuronal (valor continuo 0-10
    y su versión redondeada al entero más cercano).
    """

    # Agrupamos todos los parámetros en un diccionario para facilitar la
    # validación en bucle. Así no necesitamos repetir el mismo if para cada
    # variable individualmente.
    values = {
        "fixed_acidity":        fixed_acidity,
        "volatile_acidity":     volatile_acidity,
        "citric_acid":          citric_acid,
        "residual_sugar":       residual_sugar,
        "chlorides":            chlorides,
        "free_sulfur_dioxide":  free_sulfur_dioxide,
        "total_sulfur_dioxide": total_sulfur_dioxide,
        "density":              density,
        "pH":                   pH,
        "sulphates":            sulphates,
        "alcohol":              alcohol,
    }

    # VALIDACIÓN DE RANGOS

    # Comprobamos que cada valor esté dentro del rango observado en el
    # dataset de entrenamiento. Los modelos de ML no extrapolan bien:
    # si le damos un pH de 8.0 (fuera del rango 2.74-4.01 del dataset)
    # la predicción podría ser un número sin sentido.
    out_of_range = []
    for name, value in values.items():
        min_v, max_v = RANGES[name]   # Límites conocidos para esta feature
        if value < min_v or value > max_v:
            # Acumulamos los mensajes de error en lugar de parar al primero,
            # así el usuario recibe todos sus errores de una sola vez.
            out_of_range.append(
                f"{name}={value} (rango esperado: {min_v} - {max_v})"
            )

    if out_of_range:
        # HTTP 422 Unprocessable Entity: la petición está bien formada pero
        # los valores no cumplen las reglas de negocio. Es más específico
        # que un 400 Bad Request.
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Hay valores fuera del rango del dataset de entrenamiento.",
                "out_of_range": out_of_range,  # Lista con qué falló y cuánto
            },
        )

    # CONSTRUCCIÓN DEL VECTOR DE ENTRADA

    # La red neuronal espera un array NumPy de forma (1, 11):
    #   - 1  → una sola muestra (una fila)
    #   - 11 → once características
    # Las dobles corchetes [[ ]] crean esa forma matricial automáticamente.
    # dtype=np.float32 porque Keras trabaja internamente con float32.
    x = np.array(
        [[
            values["fixed_acidity"],
            values["volatile_acidity"],
            values["citric_acid"],
            values["residual_sugar"],
            values["chlorides"],
            values["free_sulfur_dioxide"],
            values["total_sulfur_dioxide"],
            values["density"],
            values["pH"],
            values["sulphates"],
            values["alcohol"],
        ]],
        dtype=np.float32,
    )

    # NORMALIZACIÓN CON EL SCALER


    # Durante el entrenamiento se aplicó un StandardScaler que restó la media
    # y dividió por la desviación estándar de cada feature:
    #   x_scaled = (x - media) / desv_estandar
    #
    # Es IMPRESCINDIBLE usar el mismo scaler (con los mismos parámetros)
    # que se usó al entrenar. Si normalizamos diferente, la red recibe
    # valores en una escala distinta y la predicción será incorrecta.
    x_scaled = scaler.transform(x)

    # INFERENCIA CON LA RED NEURONAL

    # model.predict() devuelve un array 2D, por ejemplo [[6.342]].
    # .flatten() lo convierte en [6.342] y [0] extrae el número escalar.
    # verbose=0 silencia la barra de progreso de Keras en la consola.
    pred = model.predict(x_scaled, verbose=0).flatten()[0]

    
    #RESPUESTA JSON
    
    return {
        # Devolvemos la entrada original para que el cliente pueda confirmar
        # qué valores se usaron (útil para depuración).
        "entrada": values,

        # Indicamos el orden de las features, útil si el cliente quiere
        # construir el vector manualmente o entender el modelo.
        "features_order": FEATURE_NAMES,

        # Predicción continua con 3 decimales — la red neuronal de regresión
        # devuelve un valor real, no necesariamente entero.
        "quality_predicha": round(float(pred), 3),

        # Versión redondeada al entero más cercano, ya que las calidades
        # del dataset original son valores enteros del 3 al 8.
        "quality_predicha_redondeada": int(round(float(pred))),
    }
