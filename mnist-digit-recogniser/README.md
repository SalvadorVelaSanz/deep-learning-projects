# Reconocedor de Dígitos Manuscritos (MNIST)

Red neuronal de clasificación multiclase que reconoce dígitos manuscritos (0–9) a partir de imágenes subidas. El modelo se entrena sobre 70 000 imágenes MNIST y se expone mediante FastAPI — sube cualquier imagen, obtén el dígito predicho y la confianza del modelo.

---

## El problema

El reconocimiento de dígitos manuscritos es un problema clásico de visión por computador y un benchmark útil para entender cómo las redes neuronales aprenden patrones espaciales. Esta implementación va más allá del notebook: el modelo entrenado se despliega como una API que gestiona subidas de imágenes reales, incluyendo redimensionado con OpenCV, conversión a escala de grises y normalización.

**Dataset:** MNIST — 60 000 imágenes de entrenamiento + 10 000 de test, 28×28 px en escala de grises, 10 clases (0–9)

---

## Sistema completo

```
formulario.html
      │  POST /predecir  (multipart/form-data)
      ▼
  FastAPI (main.py)
      │
      ├── validar tipo MIME
      ├── cv2.imdecode → escala de grises
      ├── cv2.resize(28×28, INTER_AREA)
      ├── normalizar ÷ 255 → float32
      └── reshape(1, 784)
      │
      ▼
  Modelo Keras ──────────────── modelo_mnist.keras
      │
      ▼
  { digito_predicho: 7, confianza: 0.9983 }
```

![Frontend](images/frontend.png)

---

## Preprocesado

1. **Normalización** — píxeles de [0, 255] a [0.0, 1.0] dividiendo entre 255
2. **Aplanado** — cada imagen 28×28 → vector de 784 valores con `reshape(-1, 784)`
3. **One-Hot Encoding** de etiquetas con `to_categorical` — ejemplo: `5 → [0,0,0,0,0,1,0,0,0,0]`

El preprocesado en la API replica exactamente estos pasos usando OpenCV.

---

## Arquitectura del modelo

```
Entrada (784)
  └── Dense(128, ReLU)      → 100 480 parámetros
       └── Dense(64, ReLU)  →   8 256 parámetros
            └── Dense(10, Softmax)
```

**¿Por qué dos capas ocultas?** MNIST tiene patrones espaciales más complejos que los datos tabulares. La primera capa (128 neuronas) aprende características de bajo nivel (trazos, curvas), la segunda (64 neuronas) combina esas características en patrones más abstractos que distinguen los dígitos.

**¿Por qué 128 → 64?** La reducción progresiva actúa como un embudo que fuerza al modelo a comprimir la información en representaciones cada vez más abstractas.

**¿Por qué softmax en la salida?** Softmax convierte los logits en una distribución de probabilidad sobre las 10 clases — la suma siempre es 1.0. La clase con mayor probabilidad es la predicción.

| Elemento | Valor |
|---|---|
| Parámetros totales | 109 386 |
| Loss | categorical_crossentropy |
| Optimizador | Adam |
| Batch size | 128 |
| Early Stopping | patience=10, restore_best_weights=True |
| Épocas ejecutadas | **14 de 100** |

---

## Curvas de entrenamiento

El early stopping detuvo el entrenamiento en la época 14. Ambas curvas convergen sin sobreajuste significativo.

![Curva de pérdida](images/loss.png)

![Curva de accuracy](images/accuracy.png)

---

## Resultados

| Métrica | Valor |
|---|---|
| Loss en test | 0.0853 |
| Accuracy en test | **97.50%** |

```
              precision    recall  f1-score
           0       0.99      0.99      0.99
           1       0.99      0.99      0.99
           2       0.97      0.98      0.97
           3       0.95      0.98      0.97
           4       0.98      0.98      0.98
           5       0.98      0.97      0.98
           6       0.98      0.99      0.98
           7       0.98      0.96      0.97
           8       0.95      0.98      0.96
           9       0.98      0.95      0.96
    accuracy                           0.97
```

---

## Matriz de confusión

![Matriz de confusión](images/matrix.png)

Los errores más frecuentes se dan en pares visualmente similares: 3↔5, 7↔2 y 8↔3, lo cual es consistente con la percepción humana.

---

## Ejemplos de fallos

273 errores sobre 10 000 imágenes de test (2.5%). La mayoría ocurren en dígitos ambiguos o escritos de forma atípica — casos donde incluso un humano dudaría.

![Ejemplos de fallos](images/failures.png)

Los fallos más comunes reflejan similitud visual real: un 5 escrito con el arco superior cerrado se parece a un 6, un 4 sin cerrar arriba se confunde con un 9. Las confianzas bajas en estos casos (54–67%) indican que el modelo es consciente de su incertidumbre.

---

## Limitación — imágenes fuera de dominio

El modelo solo ha visto dígitos manuscritos durante el entrenamiento. Si se le pasa una imagen de cualquier otra cosa (un objeto, una letra, un símbolo), **softmax seguirá distribuyendo el 100% de la probabilidad entre las 10 clases** y devolverá una predicción con confianza aparentemente alta aunque no tenga ningún sentido.

Esto se conoce como problema de **distribución fuera de dominio (out-of-distribution)**. Soluciones habituales en producción: umbral de confianza mínima, temperatura en softmax, o entrenar con una clase adicional de "rechazo". Para este proyecto se documenta como limitación conocida.

---

## API

**Base URL:** `http://127.0.0.1:8000`

```bash
curl -X POST http://127.0.0.1:8000/predecir \
     -F "file=@digito.png"
```

```json
{
  "digito_predicho": 7,
  "confianza": 0.9983,
  "formato_entrada_modelo": "(1, 784), float32 normalizado [0,1]"
}
```

---

## Ejecución local

```bash
pip install tensorflow fastapi uvicorn opencv-python numpy

cd api
uvicorn main:app --reload
```

Después abrir `frontend/formulario.html` en el navegador. El notebook entrena el modelo desde cero y guarda `modelo_mnist.keras` en `api/`.

---

## Estructura del proyecto

```
mnist-digit-recogniser/
├── notebook.ipynb
├── images/
│   ├── loss.png
│   ├── accuracy.png
│   ├── matrix.png
│   ├── failures.png
│   └── frontend.png
├── api/
│   ├── main.py
│   └── modelo_mnist.keras
├── frontend/
│   └── formulario.html
└── README.md
```