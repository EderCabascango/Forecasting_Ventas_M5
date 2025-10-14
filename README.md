# 🧠 Predicción de Series Temporales con LSTM Multivariado en PyTorch

## 📘 Descripción General

Este proyecto demuestra cómo construir y entrenar una **red LSTM (Long Short-Term Memory)** utilizando **PyTorch** para la predicción de series temporales **multivariadas**.  
El objetivo es predecir una variable objetivo (por ejemplo, las ventas) a partir de múltiples variables explicativas como el precio, la temperatura o promociones, mostrando cómo las LSTM pueden capturar dependencias temporales y patrones complejos en los datos.

---

## 🧱 Estructura del Proyecto

```
├── Notebook.ipynb            # Notebook principal con todo el código y visualizaciones
├── README.md                 # Descripción del proyecto (este archivo)
└── requirements.txt          # Librerías necesarias para ejecutar el notebook
```

---

## 🚀 Objetivos del Proyecto

1. Comprender la diferencia entre una **LSTM univariada** y una **LSTM multivariada**.  
2. Implementar una red LSTM capaz de usar múltiples variables de entrada.  
3. Crear un flujo completo: **preprocesamiento → entrenamiento → evaluación → visualización**.  
4. Entender las formas (`shapes`) de los tensores durante el paso por la red.

---

## ⚙️ Pipeline General

### 1️⃣ Generación de Datos Sintéticos

Se simula un dataset con 4 variables:
- **Ventas** (`ventas`): tendencia creciente con ruido.
- **Precio** (`precio`): valores aleatorios dentro de un rango.
- **Temperatura** (`temperatura`): componente estacional con ruido.
- **Promoción** (`promocion`): variable binaria (0 o 1).

Se aplica normalización con `MinMaxScaler` para estabilizar el entrenamiento.

---

### 2️⃣ Creación de Ventanas Temporales

El modelo utiliza las últimas `seq_len = 14` observaciones para predecir la venta del día siguiente.  
La función `crear_ventanas_multivariado()` transforma los datos a tensores tridimensionales:

| Variable | Dimensiones | Descripción |
|-----------|--------------|--------------|
| X | (n_muestras, secuencia, n_features) | Entrada al modelo |
| y | (n_muestras, 1) | Salida esperada |

---

### 3️⃣ Definición del Modelo

La clase `LSTM_Multivariado` incluye:
- Capa `nn.LSTM` con `batch_first=True`.
- Capa `nn.Linear` para transformar el último estado oculto en una salida escalar.

```python
class LSTM_Multivariado(nn.Module):
    def __init__(self, n_features, hidden_size, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out
```

---

### 4️⃣ Entrenamiento

- **Pérdida:** `MSELoss`  
- **Optimizador:** `Adam`  
- **Épocas:** 50  

Cada 10 épocas se imprime la pérdida para observar el progreso del entrenamiento.

---

### 5️⃣ Evaluación y Visualización

El modelo se evalúa sobre todo el dataset y se grafican las predicciones frente a los valores reales:

```python
plt.plot(ventas_original, label="Real")
plt.plot(pred_original, label="Predicho")
plt.legend()
plt.title("Predicción de Ventas con LSTM Multivariado")
plt.show()
```

El resultado esperado es que las predicciones sigan la tendencia y la estacionalidad de la serie original.

---

## 📊 Resultados Esperados

- Disminución progresiva del **Loss (MSE)**.  
- Gráfico de ventas reales vs. predichas con un ajuste visual adecuado.  
- Comprensión clara de cómo manejar múltiples entradas en redes LSTM.

---

## 📦 Requisitos de Instalación

```bash
pip install -r requirements.txt
```

---

## 📚 Librerías Utilizadas

- `numpy` → generación y manipulación de datos.
- `pandas` → (opcional) manejo de DataFrames.
- `torch` → construcción y entrenamiento del modelo LSTM.
- `matplotlib` → visualización de resultados.
- `scikit-learn` → normalización de los datos con `MinMaxScaler`.

---

## 💡 Próximos Pasos

1. Implementar **predicciones multihorizonte** (más de un día adelante).  
2. Añadir **dropout**, más capas o unidades ocultas para mejorar la generalización.  
3. Calcular métricas adicionales: **RMSE**, **MAE**, **MAPE**.  
4. Aplicar el pipeline a datos reales (por ejemplo, el dataset **M5 Forecasting de Walmart**).  

---

## ✍️ Autor

**Eder Cabascango**  
📍 Ecuador  
*Científico de Datos & Desarrollador en IA*  
🔗 [GitHub: EderCabascango](https://github.com/EderCabascango)
