from config import (
    RUTA_SALIDAS, TOTAL_REGISTROS, TEST_SIZE,
    RANDOM_STATE, VALORES_K, METRICA_DISTANCIA
)
from datos.cargador_datos import CargadorDatos
from modelos.clasificador_knn import ModeloKNN
from vistas.graficas import VisualizadorKNN


def main():
    # 1. Preparar datos (>= 10,000 registros escalados)
    cargador = CargadorDatos(
        total_registros=TOTAL_REGISTROS,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )
    X_train, X_test, y_train, y_test, nombres_clases = cargador.obtener_datos_preparados()
    print(f"Registros entrenamiento: {len(X_train)} | Registros prueba: {len(X_test)}")

    # 2. Encontrar el mejor K y evaluar modelo final
    clasificador = ModeloKNN(metrica=METRICA_DISTANCIA)
    mejor_k, errores, _ = clasificador.buscar_mejor_k(
        X_train, y_train, X_test, y_test, VALORES_K
    )

    acc_final, reporte, matriz = clasificador.entrenar_y_evaluar(
        X_train, y_train, X_test, y_test, nombres_clases
    )

    print(f"\n>>> Mejor K seleccionado: {mejor_k}")
    print(f">>> Accuracy final en prueba: {acc_final:.4f}\n")
    print("Reporte de clasificación:\n")
    print(reporte)

    # 3. Generar gráficas de análisis
    visualizador = VisualizadorKNN(RUTA_SALIDAS)
    visualizador.graficar_busqueda_k(VALORES_K, errores, mejor_k)
    visualizador.graficar_matriz_confusion(matriz, nombres_clases, mejor_k)


if __name__ == "__main__":
    main()