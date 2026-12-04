import os
import matplotlib.pyplot as plt
import numpy as np


class VisualizadorKNN:
    """Genera gráficas de selección de K y matriz de confusión."""

    def __init__(self, carpeta_salida):
        self.carpeta_salida = carpeta_salida
        os.makedirs(self.carpeta_salida, exist_ok=True)

    def graficar_busqueda_k(self, valores_k, errores, mejor_k):
        plt.figure(figsize=(9, 4.5))
        plt.plot(
            valores_k, errores,
            color="#0e639c", linestyle="--", marker="o",
            markerfacecolor="#d97706", markersize=7
        )
        plt.axvline(mejor_k, color="#28a745", linestyle=":", label=f"Mejor K = {mejor_k}")
        plt.title("Tasa de Error vs. Valor de K (KNN)")
        plt.xlabel("Número de vecinos (K)")
        plt.ylabel("Tasa de Error en Prueba")
        plt.xticks(valores_k)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        ruta = os.path.join(self.carpeta_salida, "curva_error_k.png")
        plt.savefig(ruta, dpi=150)
        plt.show()

    def graficar_matriz_confusion(self, matriz, nombres_clases, mejor_k):
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(matriz, interpolation="nearest", cmap=plt.cm.Blues)
        ax.figure.colorbar(im, ax=ax)

        ax.set(
            xticks=np.arange(matriz.shape[1]),
            yticks=np.arange(matriz.shape[0]),
            xticklabels=nombres_clases,
            yticklabels=nombres_clases,
            title=f"Matriz de Confusión (K = {mejor_k})",
            ylabel="Clase Real",
            xlabel="Clase Predicha"
        )
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

        umbral = matriz.max() / 2.0
        for i in range(matriz.shape[0]):
            for j in range(matriz.shape[1]):
                ax.text(
                    j, i, format(matriz[i, j], "d"),
                    ha="center", va="center",
                    color="white" if matriz[i, j] > umbral else "black",
                    fontsize=9
                )

        fig.tight_layout()
        ruta = os.path.join(self.carpeta_salida, "matriz_confusion.png")
        plt.savefig(ruta, dpi=150)
        plt.show()