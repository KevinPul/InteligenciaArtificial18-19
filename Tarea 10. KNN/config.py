import os

RUTA_BASE = os.path.dirname(os.path.abspath(__file__))
RUTA_SALIDAS = os.path.join(RUTA_BASE, "resultados")

# Parámetros del dataset y entrenamiento
TOTAL_REGISTROS = 15000
TEST_SIZE = 0.20             # 80% entrenamiento, 20% prueba
RANDOM_STATE = 42

# Parámetros de búsqueda para KNN
VALORES_K = list(range(1, 21, 2))   # Impares del 1 al 19
METRICA_DISTANCIA = "euclidean"