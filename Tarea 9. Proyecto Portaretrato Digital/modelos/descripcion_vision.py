import cv2
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration


class DescriptorBLIP:
    """Modelo 2: Genera descripción visual de cualquier imagen o video."""

    def __init__(self, model_id="Salesforce/blip-image-captioning-base"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Cargando Modelo 2 (BLIP) en {self.device}...")
        self.processor = BlipProcessor.from_pretrained(model_id)
        self.model = BlipForConditionalGeneration.from_pretrained(model_id).to(self.device)
        self.model.eval()

    def describir_frame(self, img_bgr):
        img_pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        inputs = self.processor(img_pil, text="a close up photo of", return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=35, num_beams=3)
        return self.processor.decode(out[0], skip_special_tokens=True).capitalize()

    def describir_video(self, ruta_video):
        cap = cv2.VideoCapture(ruta_video)
        if not cap.isOpened():
            return "No se pudo leer el video"

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        cap.set(cv2.CAP_PROP_POS_FRAMES, total // 3)
        ret, frame = cap.read()
        cap.release()

        if not ret:
            return "No se pudo extraer frame del video"
        return self.describir_frame(frame)