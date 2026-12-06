# %%
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# %%
# 1. Configuración del dispositivo y hiperparámetros
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 128
epochs = 5
learning_rate = 1e-3

# %%
# 2. Carga y preprocesamiento de datos (CIFAR-10: 50,000 registros de entrenamiento)
transform = transforms.Compose([
    transforms.ToTensor()  # Convierte las imágenes RGB [3, 32, 32] a rango [0, 1]
])

train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)

# %%
# 3. Definición de la Arquitectura del Autoencoder Convolucional
class ConvAutoencoder(nn.Module):
    def __init__(self):
        super(ConvAutoencoder, self).__init__()

        # --- ENCODER ---
        # Entrada: [B, 3, 32, 32]
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),   # [B, 16, 16, 16]
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # [B, 32, 8, 8]
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=8)                        # [B, 64, 1, 1] (Espacio Latente)
        )

        # --- DECODER ---
        # Entrada: [B, 64, 1, 1]
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=8),                                     # [B, 32, 8, 8]
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),  # [B, 16, 16, 16]
            nn.ReLU(),
            nn.ConvTranspose2d(16, 3, kernel_size=3, stride=2, padding=1, output_padding=1),   # [B, 3, 32, 32]
            nn.Sigmoid()  # Asegura que los valores de salida estén entre 0 y 1
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

# %%
# Instanciar modelo, función de pérdida y optimizador
model = ConvAutoencoder().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# %%
# 4. Bucle de Entrenamiento
print("Iniciando entrenamiento del Autoencoder Convolucional...")
for epoch in range(epochs):
    running_loss = 0.0
    for data in train_loader:
        img, _ = data  # No necesitamos las etiquetas (aprendizaje no supervisado)
        img = img.to(device)

        # Forward pass
        output = model(img)
        loss = criterion(output, img)

        # Backward pass y optimización
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * img.size(0)

    epoch_loss = running_loss / len(train_loader.dataset)
    print(f"Época [{epoch+1}/{epochs}], Pérdida (MSE): {epoch_loss:.4f}")

print("¡Entrenamiento finalizado con éxito!")

# %%
import matplotlib.pyplot as plt
import numpy as np

# 5. Cargar datos de prueba (10,000 registros)
test_dataset = datasets.CIFAR10(
    root='./data', train=False, download=True, transform=transforms.ToTensor()
)
test_loader = DataLoader(dataset=test_dataset, batch_size=5, shuffle=True)

# Obtener un lote de 5 imágenes para la visualización detallada
model.eval()
with torch.no_grad():
    images, labels = next(iter(test_loader))
    images = images.to(device)

    # Obtener el espacio latente y la reconstrucción
    latent_space = model.encoder(images)                         # Forma: [Batch, 64, 1, 1]
    latent_vector = latent_space.view(latent_space.size(0), -1)  # Aplanar a [Batch, 64]
    reconstructed = model(images)

# Mover a CPU y convertir a numpy
images = np.transpose(images.cpu().numpy(), (0, 2, 3, 1))
latent_vector = latent_vector.cpu().numpy()
reconstructed = np.transpose(reconstructed.cpu().numpy(), (0, 2, 3, 1))

# Nombres de las clases de CIFAR-10 para contexto
class_names = [
    'Avión',
    'Automóvil',
    'Pájaro',
    'Gato',
    'Ciervo',
    'Perro',
    'Rana',
    'Caballo',
    'Barco',
    'Camión',
]

# Configurar la visualización en 3 filas: Original | Latente (Bar) | Reconstruida
fig, axes = plt.subplots(3, 5, figsize=(15, 8))

for i in range(5):
    # Fila 1: Imagen Original
    axes[0, i].imshow(images[i])
    axes[0, i].axis('off')
    axes[0, i].set_title(
        f'Original:\n{class_names[labels[i]]}', fontsize=10, fontweight='bold'
    )

    # Fila 2: Espacio Latente (Vector de 64 características como barras)
    axes[1, i].bar(range(64), latent_vector[i], color='teal', alpha=0.8)
    axes[1, i].set_xlim(0, 64)
    axes[1, i].set_title('Vector Latente (64D)', fontsize=10)
    axes[1, i].tick_params(
        axis='both', which='both', bottom=False, top=False, labelbottom=False
    )

    # Fila 3: Imagen Reconstruida
    axes[2, i].imshow(reconstructed[i])
    axes[2, i].axis('off')
    axes[2, i].set_title('Reconstruida', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.show()