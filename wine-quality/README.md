# Predictor de Calidad de Vino

Red neuronal de regresión que estima la puntuación de calidad (3–8) de vinos tintos a partir de 11 mediciones físicoquímicas. El modelo entrenado se expone mediante FastAPI con frontend HTML — introduce las mediciones, obtén la puntuación predicha al instante.

---

## El problema

La evaluación de la calidad del vino la realizan tradicionalmente catadores humanos, un proceso lento y subjetivo. Este modelo aproxima esa puntuación a partir de mediciones objetivas de laboratorio: acidez, azúcar, niveles de dióxido de azufre, contenido alcohólico y más.

**Dataset:** UCI Wine Quality (`winequality-red.csv`) — 1 599 vinos tintos portugueses, 11 variables, sin valores nulos. Variable objetivo: `quality` (entero 3–8)

---

## Sistema completo

```
formulario.html
      │  GET /predecir?fixed_acidity=7.4&...
      ▼
  FastAPI (main.py)
      │  validar rangos → cargar scaler → transformar → predecir
      ▼
  StandardScaler ──────────────────── scaler_vinos.pkl
      │
      ▼
  Modelo Keras ────────────────────── modelo_vinos.keras
      │
      ▼
  { quality_predicha: 5.88, quality_predicha_redondeada: 6 }
```

![Frontend](images/frontend.png)

---

## Distribución de la variable objetivo

La mayoría de los vinos se concentran entre calidad 5 y 6 — más del 80% del dataset. Las puntuaciones extremas (3 y 8) tienen muy pocas muestras, lo que limita la capacidad del modelo en esos rangos.

![Distribución de calidades](images/class_distribution.png)

| Calidad | Nº de vinos |
|---|---|
| 3 | 10 |
| 4 | 53 |
| 5 | 681 |
| 6 | 638 |
| 7 | 199 |
| 8 | 18 |

---

## Análisis exploratorio (EDA)

### Valores nulos

El dataset no contiene ningún valor nulo — no se requiere imputación.

### Outliers

Varias variables presentan outliers notables: `total sulfur dioxide`, `chlorides` y `residual sugar` tienen valores extremos superiores al rango habitual. Al no estar asociados a una clase específica, se dejan sin recortar — la red neuronal es robusta a este tipo de variación con StandardScaler aplicado.

![Outliers](images/outliers.png)

### Variables por nivel de calidad

Los boxplots agrupados por calidad revelan los patrones más claros: el **alcohol** sube progresivamente con la calidad (calidad 8 tiene medianas claramente superiores), mientras que la **volatile acidity** disminuye a medida que sube la calidad. Estas son las variables con mayor poder discriminante.

![Variables por calidad](images/boxplots_by_quality.png)

### Poder predictivo: Pearson vs Información Mutua

La información mutua (`mutual_info_regression`) confirma que **alcohol** es con diferencia la variable más predictiva (IM ~0.18), seguida de `density`, `sulphates` y `volatile acidity`. Pearson e IM coinciden en el ranking, lo que indica que las relaciones con `quality` son principalmente lineales en este dataset.

![Pearson vs Información Mutua](images/correlation_vs_mutual.png)

### Matriz de correlación

![Matriz de correlación](images/correlation_matrix.png)

---

## Preprocesado

El dataset es limpio — sin valores nulos — pero el escalado es imprescindible: `free_sulfur_dioxide` puede llegar a 72 mientras `density` ronda 1.0.

- Split 80/20 **antes** de ajustar el scaler — sin data leakage
- `StandardScaler` ajustado solo sobre train → exportado como `scaler_vinos.pkl`
- Resultado: X_train (1 279, 11) · X_test (320, 11)

---

## Arquitectura del modelo

```
Entrada (11 variables)
  └── Dense(64, ReLU)
       └── Dense(1, lineal)
```

**¿Por qué una sola capa oculta?** El dataset tiene 1 599 registros y 11 variables — relativamente pequeño. Una arquitectura más profunda tendería a sobreajustar. Dense(64) con ReLU es suficiente para capturar las relaciones no lineales entre las variables y la calidad.

**¿Por qué salida lineal?** La variable objetivo es continua. Aplicar sigmoid o ReLU en la salida acotaría el rango de predicción artificialmente.

| Elemento | Valor |
|---|---|
| Loss | MSE |
| Métrica | MAE |
| Optimizador | Adam |
| Early Stopping | patience=15, restore_best_weights=True |
| Épocas ejecutadas | ~150 de 300 |

---

## Curvas de entrenamiento

Train y validación convergen de forma muy ajustada — sin sobreajuste significativo.

![Curva de pérdida (MSE)](images/loss.png)

![Curva de MAE](images/MAE.png)

---

## Resultados

| Métrica | Valor |
|---|---|
| MSE en test | 0.3748 |
| **RMSE en test** | **0.6122** |
| **MAE en test** | **0.4894** |
| R² en test | 0.4265 |

El MAE de ~0.49 significa que el modelo se equivoca típicamente en menos de medio punto de calidad. El R² de ~0.43 refleja la dificultad inherente del dataset: las puntuaciones son juicios humanos ruidosos y la mayoría de los vinos se concentran en calidades 5–6.

---

## Predicciones vs valores reales

![Calidad real vs predicha](images/eval.png)

La predicción sigue el patrón general de la calidad real, acertando la tendencia aunque suavizando los picos extremos — comportamiento esperable en regresión sobre un target con poca varianza.

---

## Experimento — Sample weights en calidades extremas

Se probó asignar mayor peso a los ejemplos de calidades extremas durante el entrenamiento (calidades 3/8 → peso 4x, calidades 4/7 → peso 2x) para que el modelo les prestase más atención.

| Métrica | Sin pesos | Con pesos |
|---|---|---|
| MAE  | 0.4894 | 0.5052 |
| RMSE | 0.6122 | 0.6475 |
| R²   | 0.4265 | 0.3585 |

Los pesos empeoran el modelo en todas las métricas globales. La mejora en calidad 4 (−0.14 MAE) no compensa el deterioro en calidades 5 y 6, que representan más del 80% del dataset. **Se mantiene el modelo sin pesos.**

---

## API

**Base URL:** `http://127.0.0.1:8000`

```bash
curl "http://127.0.0.1:8000/predecir?fixed_acidity=7.4&volatile_acidity=0.70\
&citric_acid=0.00&residual_sugar=1.9&chlorides=0.076&free_sulfur_dioxide=11\
&total_sulfur_dioxide=34&density=0.9978&pH=3.51&sulphates=0.56&alcohol=9.4"
```

```json
{
  "quality_predicha": 5.421,
  "quality_predicha_redondeada": 5
}
```

Valores fuera del rango de entrenamiento devuelven HTTP 422 con mensaje descriptivo.

---

## Ejecución local

```bash
pip install tensorflow scikit-learn fastapi uvicorn joblib numpy

cd api
uvicorn main:app --reload
```

El notebook genera `modelo_vinos.keras` y `scaler_vinos.pkl` directamente en `api/`.

---

## Estructura del proyecto

```
wine-quality/
├── notebook.ipynb
├── images/
│   ├── class_distribution.png
│   ├── outliers.png
│   ├── boxplots_by_quality.png
│   ├── correlation_vs_mutual.png
│   ├── correlation_matrix.png
│   ├── loss.png
│   ├── MAE.png
│   ├── eval.png
│   └── frontend.png
├── api/
│   ├── main.py
│   ├── modelo_vinos.keras
│   └── scaler_vinos.pkl
├── frontend/
│   └── formulario.html
└── README.md
```