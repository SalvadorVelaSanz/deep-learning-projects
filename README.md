# Deep Learning Projects

Cuatro proyectos de deep learning construidos con Keras y PyTorch, cada uno abordando un problema distinto: clasificación binaria sobre datos CRM reales, regresión sobre mediciones físicoquímicas, reconocimiento de imágenes y exploración del bucle de entrenamiento desde cero.

Dos de los proyectos incluyen backend FastAPI y frontend HTML — el modelo entrenado se expone como API y se consume desde el navegador.

---

## Proyectos

| Proyecto | Tipo | Dataset | Stack | API |
|---|---|---|---|---|
| [Lead Conversion](#lead-conversion) | Clasificación binaria | Leads.csv — 9 240 registros | Keras · sklearn · pandas | No |
| [Wine Quality](#wine-quality) | Regresión | UCI Wine Quality — 1 599 registros | Keras · FastAPI · joblib | Sí |
| [MNIST Digit Recogniser](#mnist-digit-recogniser) | Clasificación multiclase | MNIST — 70 000 imágenes | Keras · FastAPI · OpenCV | Sí |
| [PyTorch Training Loop](#pytorch-training-loop) | Clasificación binaria | Pima Indians Diabetes — 768 registros | PyTorch · SMOTE · sklearn | No |

---

## Lead Conversion

Predice si un cliente potencial acabará convirtiendo usando un dataset CRM real con valores nulos, tipos mixtos y clases moderadamente desequilibradas (61.5% no convierten, 38.5% sí).

EDA completo con análisis de nulos, outliers (IQR), información mutua vs Pearson y recorte por percentiles sin data leakage. Pipeline sin leakage: split → imputación → OHE → StandardScaler. Arquitectura `Dense → BatchNorm → ReLU → Dropout(0.4)` con EarlyStopping.

**Resultados:** Accuracy 93.4% · Precision 92% · Recall 91% (clase positiva)

[`lead-conversion/`](./lead-conversion/)

---

## Wine Quality

Red de regresión que estima la calidad del vino (3–8) a partir de 11 variables físicoquímicas. Desplegado como servicio FastAPI con frontend HTML.

EDA con boxplots por nivel de calidad e información mutua. Experimento comparativo con `sample_weight` — los pesos empeoran el modelo global (MAE 0.489 → 0.505), se mantiene el modelo sin pesos. Salida lineal deliberada para no acotar el rango de predicción.

**Resultados:** MAE 0.489 · RMSE 0.612 · R² 0.427

[`wine-quality/`](./wine-quality/)

---

## MNIST Digit Recogniser

Clasifica dígitos manuscritos (0–9) desde imágenes subidas. La API usa OpenCV para redimensionar a 28×28, convertir a escala de grises y normalizar — replicando exactamente el preprocesado del entrenamiento.

EarlyStopping disparado en época 14 de 100. Incluye análisis de fallos (273 errores sobre 10 000) y documentación de la limitación out-of-distribution de softmax.

**Resultados:** Accuracy 97.50% · Loss 0.0853

[`mnist-digit-recogniser/`](./mnist-digit-recogniser/)

---

## PyTorch Training Loop

Clasificación binaria de diabetes escrito en PyTorch puro — sin `model.fit()`. Cada paso del bucle (zero_grad, forward, backward, step) está escrito explícitamente para hacer visible lo que Keras abstrae.

SMOTE para balancear clases antes del entrenamiento. La red supera a Logistic Regression (67.3%) y Random Forest (61.8%) en recall de diabéticos — la métrica relevante en un contexto clínico donde el coste de un falso negativo es mayor que el de un falso positivo.

**Resultados:** Recall diabéticos 72.7% · Accuracy 70.1%

[`pytorch-training-loop/`](./pytorch-training-loop/)

---

## Estructura del repositorio

```
deep-learning-projects/
│
├── lead-conversion/
│   ├── README.md
│   ├── notebook.ipynb
│   ├── requirements.txt
│   ├── images/
│   └── dataset/
│       └── Leads.csv
│
├── wine-quality/
│   ├── README.md
│   ├── notebook.ipynb
│   ├── requirements.txt
│   ├── images/
│   ├── api/
│   │   ├── main.py
│   │   ├── modelo_vinos.keras
│   │   └── scaler_vinos.pkl
│   └── frontend/
│       └── formulario.html
│
├── mnist-digit-recogniser/
│   ├── README.md
│   ├── notebook.ipynb
│   ├── requirements.txt
│   ├── images/
│   ├── api/
│   │   ├── main.py
│   │   └── modelo_mnist.keras
│   └── frontend/
│       └── formulario.html
│
└── pytorch-training-loop/
    ├── README.md
    ├── notebook.ipynb
    ├── requirements.txt
    ├── images/
    └── data/
        └── diabetes.csv
```

---

## Requisitos

Cada subcarpeta tiene su propio `requirements.txt` con las dependencias exactas del proyecto. Python 3.13 recomendado.

```bash
pip install -r requirements.txt
```

---

## Autor

**Salvador Vela Sanz** — [LinkedIn](https://www.linkedin.com/in/salvador-vela-sanz-17a056402/) · [GitHub](https://github.com/SalvadorVelaSanz)