# Clasificador K-Nearest Neighbors (KNN)

Implementación modular en Python de un modelo de clasificación supervisada basado en **K-Vecinos Más Cercanos (KNN)** utilizando `scikit-learn` sobre un conjunto de **15,000 registros** reales del dataset *Forest Covertype* (54 características numéricas/binarias y 7 clases de cobertura forestal).

## Flujo del algoritmo

1. **Preprocesamiento (`datos/cargador_datos.py`)**: Descarga el dataset mediante `fetch_covtype`, extrae una muestra estratificada de 15,000 filas (12,000 para entrenamiento y 3,000 para prueba) y estandariza las variables con `StandardScaler` ajustado exclusivamente sobre el conjunto de entrenamiento para evitar fuga de datos.
2. **Selección de hiperparámetro $K$ (`modelos/clasificador_knn.py`)**: Evalúa valores impares de $K$ entre 1 y 19 usando distancia Euclidiana (`metric="euclidean"`), selecciona automáticamente el valor con menor tasa de error en prueba ($K = 1$, *accuracy* de `0.7797`) y genera el reporte de precisión, *recall* y *F1-score* por clase.
3. **Visualización (`vistas/graficas.py`)**: Genera y guarda en `resultados/` la gráfica de **Tasa de Error vs. Valor de K** y la **Matriz de Confusión**.

## Estructura del proyecto

* **`main.py`**: Orquesta la carga de datos, búsqueda de $K$, evaluación y generación de gráficas.
* **`config.py`**: Define el tamaño de la muestra (`TOTAL_REGISTROS = 15000`), proporción de prueba (`0.20`), rango de $K$ y métrica de distancia.
* **`datos/cargador_datos.py`**: Clase `CargadorDatos` para extracción estratificada y escalado.
* **`modelos/clasificador_knn.py`**: Clase `ModeloKNN` con búsqueda de $K$ y cálculo de métricas.
* **`vistas/graficas.py`**: Clase `VisualizadorKNN` para exportar las gráficas con `matplotlib`.

## Instalación y ejecución

Requiere **Python 3.10 o superior**.

1. Instalar dependencias:
```bash
pip install scikit-learn pandas numpy matplotlib