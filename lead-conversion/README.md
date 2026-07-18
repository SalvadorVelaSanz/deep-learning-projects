# Predictor de Conversión de Leads

Red neuronal de clasificación binaria que predice si un cliente potencial acabará convirtiendo, entrenada sobre un dataset CRM real con valores nulos, tipos mixtos y clases moderadamente desequilibradas.

---

## El problema

Los equipos de ventas generan miles de leads al mes. La mayoría no convertirán. Este modelo aprende qué señales comportamentales y de perfil predicen mejor la conversión, para que el esfuerzo comercial se concentre donde realmente importa.

**Dataset:** `Leads.csv` — 9 240 registros, 37 columnas. Variable objetivo: `Converted` (0 / 1)

---

## Distribución de clases

El dataset presenta un desequilibrio moderado: el 61.5% de los leads no convierten frente al 38.5% que sí lo hacen.

![Distribución de clases](images/class_distribution.png)

---

## Análisis exploratorio (EDA)

### Valores nulos

El dataset tiene valores nulos en múltiples columnas, concentrados especialmente en variables de scoring Asymmetrique y columnas de perfil.

![Mapa de valores nulos](images/null_map.png)

### Outliers

Boxplots de las variables numéricas para detectar valores extremos. `Asymmetrique Activity Score` presenta un 14.3% de outliers según el método IQR.

![Outliers](images/outliers.png)

### Correlación con el target

La información mutua revela que `Total Time Spent on Website` es la variable más predictiva, mientras que `Page Views Per Visit` tiene información mutua = 0.0000 — sin ninguna dependencia estadística con `Converted`, ni lineal ni no lineal. Se elimina del dataset.

![Pearson vs Información Mutua](images/correlation_vs_mutual.png)

### Matriz de correlación

![Matriz de correlación](images/correlation_matrix.png)

---

## Pipeline de preprocesado

Construido para evitar data leakage — el split train/test ocurre antes de calcular ninguna estadística:

1. **Eliminar columnas no informativas** — identificadores y columnas de varianza cero
2. **Eliminar `Page Views Per Visit`** — IM = 0.0000, sin dependencia estadística con el target
3. **Split primero** — 80% entrenamiento / 20% test
4. **Recorte de outliers** — `Asymmetrique Activity Score` recortado al percentil 5–95 calculado sobre train (p5=12.0, p95=17.0), aplicado con `.clip()` para usar los mismos límites en test
5. **Imputar numéricas** con mediana del train; **imputar categóricas** con `'Unknown'`
6. **Codificar flags binarios** (`Yes/No → 1/0`) manualmente
7. **Codificación ordinal** — índice Asymmetrique mapeado a `{Low: 1, Medium: 2, High: 3}`
8. **One-Hot Encoding** de nominales — `fit` solo en train, `transform` en ambos
9. **StandardScaler** — `fit` solo en train

---

## Arquitectura del modelo

```
Entrada (n_features)
  └── Input(shape=(n_features,))
       └── Dense(64) → BatchNorm → ReLU → Dropout(0.4)
            └── Dense(32) → BatchNorm → ReLU → Dropout(0.4)
                 └── Dense(1) → Sigmoid
```

| Elemento | Valor |
|---|---|
| Loss | binary_crossentropy |
| Optimizador | Adam |
| Épocas | 100 (techo) · EarlyStopping patience=15 |
| Dropout | 0.4 |
| Batch size | 32 · validation_split=0.2 |

---

## Curvas de entrenamiento

![Curva de pérdida](images/loss.png)

![Curva de accuracy](images/accuracy.png)

---

## Resultados

| Métrica | Valor |
|---|---|
| Loss en test | 0.182 |
| Accuracy en test | **93.4%** |

```
                   precision    recall  f1-score   support
No convertido (0)       0.94      0.95      0.95      1136
   Convertido (1)       0.92      0.91      0.91       712
         accuracy                           0.93      1848
```

---

## Matriz de confusión

![Matriz de confusión](images/matrix.png)

De 1848 muestras de test: 1073 verdaderos negativos, 650 verdaderos positivos, 63 falsos positivos y 62 falsos negativos.

---

## Ejecución local

```bash
pip install tensorflow scikit-learn pandas numpy matplotlib

# Abrir notebook.ipynb en Jupyter o VS Code
# Dataset en: dataset/Leads.csv
```

---

## Estructura del proyecto

```
lead-conversion/
├── notebook.ipynb
├── images/
│   ├── class_distribution.png
│   ├── null_map.png
│   ├── outliers.png
│   ├── correlation_matrix.png
│   ├── correlation_vs_mutual.png
│   ├── loss.png
│   ├── accuracy.png
│   └── matrix.png
├── dataset/
│   └── Leads.csv
└── README.md
```