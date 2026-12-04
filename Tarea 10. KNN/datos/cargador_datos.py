from sklearn.datasets import fetch_covtype
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class CargadorDatos:
    """Descarga, filtra, divide y escala el dataset para KNN."""

    def __init__(self, total_registros=15000, test_size=0.20, random_state=42):
        self.total_registros = total_registros
        self.test_size = test_size
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.nombres_clases = [
            "Spruce/Fir", "Lodgepole Pine", "Ponderosa Pine",
            "Cottonwood/Willow", "Aspen", "Douglas-fir", "Krummholz"
        ]

    def obtener_datos_preparados(self):
        print("Cargando dataset Covertype...")
        dataset = fetch_covtype(as_frame=True)
        df = dataset.frame

        # Muestra estratificada para mantener la proporción real de las 7 clases
        df_muestra, _ = train_test_split(
            df,
            train_size=self.total_registros,
            stratify=df["Cover_Type"],
            random_state=self.random_state
        )

        X = df_muestra.drop(columns=["Cover_Type"])
        y = df_muestra["Cover_Type"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            stratify=y,
            random_state=self.random_state
        )

        # Escalado indispensable en algoritmos basados en distancia
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        return X_train_scaled, X_test_scaled, y_train, y_test, self.nombres_clases