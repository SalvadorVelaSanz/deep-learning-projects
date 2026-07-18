# Bucle de Entrenamiento con PyTorch desde Cero

Red neuronal de clasificación binaria construida en PyTorch **sin** abstracciones de alto nivel como `model.fit()`. El objetivo es hacer visible lo que ocurre en cada paso del entrenamiento: forward pass, cálculo de la pérdida, backpropagation y actualización de pesos.

> Keras gestiona todo esto automáticamente. Este notebook lo escribe a mano.

**Dataset:** [Pima Indians Diabetes](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) — 768 registros, 8 variables clínicas. Variable objetivo: `Outcome` (0 = no diabético, 1 = diabético)

---

## Distribución de clases

El dataset presenta desequilibrio de clases: 65.1% no diabéticos vs 34.9% diabéticos. Se aplica **SMOTE** para balancear el conjunto de entrenamiento antes de entrenar.

![Distribución de clases](images/class_distribution.png)

| Clase | Registros | Porcentaje |
|---|---|---|
| No diabético (0) | 500 | 65.1% |
| Diabético (1) | 268 | 34.9% |

---

## Exploración del dataset

La glucosa es la variable con mayor poder discriminante entre diabéticos y no diabéticos. El IMC también muestra separación clara entre clases.

![Distribución de glucosa e IMC por clase](images/glucose_IMC_distribution.png)

![Matriz de correlación](images/correlation_matrix.png)

---

## Preprocesado

```python
# 1. Split train/test — 80/20
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# → X_train: (614, 8) | X_test: (154, 8)

# 2. StandardScaler — ajustado solo en train
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# 3. SMOTE — balanceo de clases solo en train
# Antes: 0 → 401, 1 → 213
# Después: 0 → 401, 1 → 401
```

SMOTE genera muestras sintéticas de la clase minoritaria interpolando entre ejemplos reales — se aplica solo sobre train para no contaminar el test.

---

## Arquitectura del modelo

```python
class NeuralNet(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.hidden = nn.Linear(input_size, 16)
        self.relu   = nn.ReLU()
        self.output = nn.Linear(16, 1)

    def forward(self, x):
        return self.output(self.relu(self.hidden(x)))
```

| Elemento | Valor |
|---|---|
| Parámetros totales | 161 |
| Loss | BCEWithLogitsLoss |
| Optimizador | Adam (lr=0.001) |
| Épocas | 50 · Batch size: 32 |

Arquitectura deliberadamente simple — el foco es el bucle de entrenamiento, no maximizar la accuracy.

---

## El bucle de entrenamiento — paso a paso

A diferencia de `model.fit()` en Keras, en PyTorch cada paso es explícito:

```python
for epoch in range(NUM_EPOCHS):
    model.train()
    for X_batch, y_batch in train_loader:

        optimizer.zero_grad()          # 1. Limpiar gradientes acumulados
        outputs = model(X_batch)       # 2. Forward pass
        loss = criterion(outputs, y_batch)  # 3. Calcular pérdida
        loss.backward()                # 4. Backpropagation
        optimizer.step()               # 5. Actualizar pesos
```

### ¿Por qué cada paso?

- **`zero_grad()`** — PyTorch acumula gradientes por defecto. Sin esto, se suman a los del batch anterior.
- **`forward pass`** — los datos atraviesan `Linear → ReLU → Linear` y producen un logit.
- **`loss.backward()`** — calcula el gradiente de la pérdida respecto a cada peso.
- **`optimizer.step()`** — Adam usa esos gradientes para actualizar los pesos.

---

## Curvas de entrenamiento

La pérdida desciende de forma ruidosa pero con tendencia clara. La accuracy se estabiliza en torno al 77–80% durante el entrenamiento con SMOTE.

![Pérdida y accuracy durante el entrenamiento](images/loss_and_accuracy.png)

---

## Resultados

| Métrica | Valor |
|---|---|
| Accuracy en test | **69.5%** |

```
              precision    recall  f1-score   support

           0       0.82      0.68      0.74        99
           1       0.56      0.73      0.63        55

    accuracy                           0.69       154
   macro avg       0.69      0.70      0.69       154
weighted avg       0.72      0.69      0.70       154
```

La accuracy de test (69.5%) es inferior a la de entrenamiento (~77%) — esperable con un modelo de 161 parámetros sobre un dataset clínico con bastante ruido. El recall del 73% en diabéticos es el número más relevante en este contexto: el coste de un falso negativo (no detectar diabetes) es mayor que el de un falso positivo.

---

## Matriz de confusión

![Matriz de confusión](images/confussion_matrix.png)

De 154 muestras de test: 67 verdaderos negativos, 40 verdaderos positivos, 32 falsos positivos y 15 falsos negativos.

---

## Ejecución local

```bash
pip install torch scikit-learn imbalanced-learn pandas numpy matplotlib

# Abrir notebook.ipynb en Jupyter o VS Code
# Dataset en: data/diabetes.csv
```

---

## Estructura del proyecto

```
pytorch-training-loop/
├── notebook.ipynb
├── images/
│   ├── class_distribution.png
│   ├── glucose_IMC_distribution.png
│   ├── correlation_matrix.png
│   ├── loss_and_accuracy.png
│   └── confussion_matrix.png
├── data/
│   └── diabetes.csv
└── README.md
```