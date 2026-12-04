# Portarretrato Digital con IA

Aplicación de escritorio en Python que funciona como un portarretrato inteligente: permite cargar o capturar fotos y videos desde la cámara web, mejorar su calidad visual y generar automáticamente una descripción en texto de lo que aparece en pantalla.

## Modelos de IA utilizados

La aplicación combina dos redes neuronales preentrenadas cargadas mediante la librería `transformers`:

1. **Swin2SR (`modelos/mejorador_ia.py`)**
   Es una red basada en *Swin Transformers* diseñada para super-resolución y restauración de imágenes. Su función en el sistema es tomar imágenes de baja resolución o con compresión y reconstruir bordes y texturas para aumentar su nitidez. Antes de pasar la imagen por Swin2SR, se aplica un filtro de reducción de ruido (`cv2.fastNlMeansDenoisingColored`) para evitar que la red amplifique grano o artefactos. En los videos, este modelo se ejecuta únicamente al pausar la reproducción para no comprometer los fotogramas por segundo.

2. **BLIP (`Salesforce/blip-image-captioning-base` en `modelos/descripcion_vision.py`)**
   Es un modelo multimodal de visión y lenguaje (*image captioning*) que recibe una imagen y produce una oración describiendo la escena. Dentro de la aplicación cumple tres tareas:
   * Describe cada fotografía al momento de subirla o capturarla.
   * Extrae un fotograma ubicado al primer tercio de duración de los videos importados para generar su descripción inicial.
   * Analiza en segundo plano el fotograma actual cada 2 segundos mientras un video está en reproducción para actualizar lo que ocurre en tiempo real.

## Estructura del código

* **`main.py`**: Punto de entrada que instancia ambos modelos y lanza la interfaz gráfica.
* **`config.py`**: Define `RUTA_BASE` y las tuplas de extensiones permitidas (`EXT_IMAGENES` y `EXT_VIDEOS`).
* **`modelos/mejorador_ia.py`**: Contiene la lógica de preprocesamiento e inferencia de Swin2SR.
* **`modelos/descripcion_vision.py`**: Contiene la clase `DescriptorBLIP`, encargada de convertir los arreglos BGR de OpenCV a formato RGB (`PIL.Image`) y ejecutar la generación de texto con *beam search* (`num_beams=3`).
* **`ui/portarretrato.py`**: Implementa la clase `PortarretratoDigital` en Tkinter. Administra el bucle de la cámara web, el reproductor de video con barra de progreso interactiva, el modo de comparación lado a lado (Original vs. Swin2SR), la ejecución en hilos secundarios (`threading`) para evitar que la ventana se congele durante la inferencia y el guardado persistente en `galeria_guardada/registro.json`.

## Instalación y ejecución

Requiere **Python 3.10 o superior**. Si el equipo cuenta con una GPU NVIDIA y CUDA instalado, PyTorch la utilizará automáticamente para acelerar ambos modelos; de lo contrario, se ejecutarán en CPU.

1. Instalar las dependencias:
```bash
pip install torch torchvision transformers opencv-python Pillow numpy