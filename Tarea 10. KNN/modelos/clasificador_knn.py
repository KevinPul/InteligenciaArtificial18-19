import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


class ModeloKNN:
    """Gestiona la búsqueda de hiperparámetro K, entrenamiento y evaluación."""

    def __init__(self, metrica="euclidean"):
        self.metrica = metrica
        self.mejor_k = None
        self.modelo = None

    def buscar_mejor_k(self, X_train, y_train, X_test, y_test, valores_k):
        errores = []
        accuracies = []

        print("\nEvaluando valores de K...")
        for k in valores_k:
            knn = KNeighborsClassifier(
                n_neighbors=k,
                metric=self.metrica,
                n_jobs=-1
            )
            knn.fit(X_train, y_train)
            predicciones = knn.predict(X_test)

            acc = accuracy_score(y_test, predicciones)
            err = np.mean(predicciones != y_test)

            accuracies.append(acc)
            errores.append(err)
            print(f"  K = {k:2d}  |  Accuracy: {acc:.4f}  |  Tasa de error: {err:.4f}")

        indice_optimo = int(np.argmin(errores))
        self.mejor_k = valores_k[indice_optimo]
        return self.mejor_k, errores, accuracies

    def entrenar_y_evaluar(self, X_train, y_train, X_test, y_test, nombres_clases, k=None):
        if k is not None:
            self.mejor_k = k

        self.modelo = KNeighborsClassifier(
            n_neighbors=self.mejor_k,
            metric=self.metrica,
            n_jobs=-1
        )
        self.modelo.fit(X_train, y_train)
        y_pred = self.modelo.predict(X_test)

        acc_final = accuracy_score(y_test, y_pred)
        reporte = classification_report(y_test, y_pred, target_names=nombres_clases)
        matriz = confusion_matrix(y_test, y_pred)

        return acc_final, reporte, matriz