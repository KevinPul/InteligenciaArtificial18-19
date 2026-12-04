import cv2
import torch
import numpy as np
from PIL import Image
from transformers import Swin2SRImageProcessor, Swin2SRForImageSuperResolution


class MejoradorSwin2SR:
    """Modelo 1: Súper-resolución y mejora de calidad con Swin2SR."""

    def __init__(self, model_id="caidas/swin2SR-lightweight-x2-64"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Cargando Modelo 1 (Swin2SR) en {self.device}...")
        self.processor = Swin2SRImageProcessor.from_pretrained(model_id)
        self.model = Swin2SRForImageSuperResolution.from_pretrained(model_id).to(self.device)
        self.model.eval()

    def mejorar_frame(self, img_bgr, max_lado=480):
        h, w = img_bgr.shape[:2]
        escala = min(1.0, max_lado / max(h, w))
        if escala < 1.0:
            entrada_bgr = cv2.resize(img_bgr, (int(w * escala), int(h * escala)), interpolation=cv2.INTER_AREA)
        else:
            entrada_bgr = img_bgr

        img_pil = Image.fromarray(cv2.cvtColor(entrada_bgr, cv2.COLOR_BGR2RGB))
        inputs = self.processor(img_pil, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        salida = outputs.reconstruction.data.squeeze().float().cpu().clamp_(0, 1).numpy()
        salida = np.moveaxis(salida, source=0, destination=-1)
        salida_rgb = (salida * 255.0).round().astype(np.uint8)
        return cv2.cvtColor(salida_rgb, cv2.COLOR_RGB2BGR)