import os
import json
import time
import shutil
import threading
import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk

from config import EXT_IMAGENES, EXT_VIDEOS, RUTA_BASE


class PortarretratoDigital:
    def __init__(self, mejorador, descriptor, ancho=980, alto=640):
        self.mejorador = mejorador
        self.descriptor = descriptor
        self.ancho = ancho
        self.alto = alto

        self.carpeta_galeria = os.path.join(RUTA_BASE, "galeria_guardada")
        self.ruta_registro = os.path.join(self.carpeta_galeria, "registro.json")
        os.makedirs(self.carpeta_galeria, exist_ok=True)

        self.usar_mejora = True
        self.modo_comparar = False
        self.pausado = False
        self.elementos = []
        self.indice_actual = 0

        self.cap_video = None
        self.total_frames_video = 1
        self.fps_video = 25.0
        self.cap_camara = None
        self.camara_activa = False
        self.grabando_video = False
        self.video_writer = None
        self.ruta_video_grabado = None
        self.nombre_video_grabado = None

        self.ultimo_frame_cam = None
        self.ultimo_frame_video = None
        self.frame_pausado_mej = None
        self.after_id = None
        self.photo_ref = None

        self.procesando = False
        self.token_vista = 0
        self.cerrando = False

        self._construir_ui()
        self._cargar_persistencia()
        self._mostrar_actual()

    def _construir_ui(self):
        self.root = tk.Tk()
        self.root.title("Portarretrato Digital IA (Swin2SR + BLIP)")
        self.root.geometry(f"{self.ancho}x{self.alto}")
        self.root.configure(bg="#121212")
        self.root.protocol("WM_DELETE_WINDOW", self._cerrar)

        barra_top = tk.Frame(self.root, bg="#1e1e1e", pady=8)
        barra_top.pack(fill=tk.X)

        estilo_btn = {"bg": "#2d2d30", "fg": "white", "activebackground": "#3e3e42",
                      "activeforeground": "white", "relief": tk.FLAT, "padx": 9, "pady": 6,
                      "font": ("Segoe UI", 9, "bold"), "cursor": "hand2"}

        tk.Button(barra_top, text="Subir Foto/Video", command=self._subir_multimedia, **estilo_btn).pack(side=tk.LEFT, padx=3)

        self.btn_camara = tk.Button(barra_top, text="Camara (Foto/Video)", command=self._toggle_camara,
                                    bg="#0e639c", fg="white", activebackground="#1177bb",
                                    activeforeground="white", relief=tk.FLAT, padx=9, pady=6,
                                    font=("Segoe UI", 9, "bold"), cursor="hand2")
        self.btn_camara.pack(side=tk.LEFT, padx=3)

        self.btn_capturar = tk.Button(barra_top, text="Capturar Foto", command=self._capturar_foto,
                                      bg="#28a745", fg="white", activebackground="#218838",
                                      activeforeground="white", relief=tk.FLAT, padx=9, pady=6,
                                      font=("Segoe UI", 9, "bold"), cursor="hand2")

        self.btn_grabar = tk.Button(barra_top, text="Grabar Video", command=self._toggle_grabacion,
                                    bg="#d97706", fg="white", activebackground="#b45309",
                                    activeforeground="white", relief=tk.FLAT, padx=9, pady=6,
                                    font=("Segoe UI", 9, "bold"), cursor="hand2")

        tk.Button(barra_top, text="< Anterior", command=self._anterior, **estilo_btn).pack(side=tk.LEFT, padx=3)
        tk.Button(barra_top, text="Siguiente >", command=self._siguiente, **estilo_btn).pack(side=tk.LEFT, padx=3)

        self.btn_mejora = tk.Button(barra_top, text="Mejora IA: ON", command=self._toggle_mejora, **estilo_btn)
        self.btn_mejora.pack(side=tk.LEFT, padx=3)

        self.btn_comparar = tk.Button(barra_top, text="Comparar: OFF", command=self._toggle_comparar, **estilo_btn)
        self.btn_comparar.pack(side=tk.LEFT, padx=3)

        tk.Button(barra_top, text="Borrar Actual", command=self._borrar_actual,
                  bg="#8b1e1e", fg="white", activebackground="#a82424",
                  activeforeground="white", relief=tk.FLAT, padx=9, pady=6,
                  font=("Segoe UI", 9, "bold"), cursor="hand2").pack(side=tk.RIGHT, padx=5)

        self.barra_inf = tk.Frame(self.root, bg="#1e1e1e", pady=8, padx=12)
        self.barra_inf.pack(side=tk.BOTTOM, fill=tk.X)

        self.lbl_estado = tk.Label(self.barra_inf, text="Listo", bg="#1e1e1e", fg="#9cdcfe",
                                   anchor="w", font=("Segoe UI", 10))
        self.lbl_estado.pack(fill=tk.X)

        self.lbl_desc = tk.Label(self.barra_inf, text="Vision (BLIP): Sin multimedia cargada",
                                 bg="#1e1e1e", fg="white", anchor="w",
                                 font=("Segoe UI", 12, "bold"), wraplength=self.ancho - 30, justify="left")
        self.lbl_desc.pack(fill=tk.X, pady=(2, 0))

        self.frame_controles_video = tk.Frame(self.barra_inf, bg="#1e1e1e", pady=6)

        estilo_vid = {"bg": "#2d2d30", "fg": "white", "activebackground": "#0e639c",
                      "activeforeground": "white", "relief": tk.FLAT, "padx": 10, "pady": 3,
                      "font": ("Segoe UI", 9, "bold"), "cursor": "hand2"}

        tk.Button(self.frame_controles_video, text="|< Anterior", command=self._anterior, **estilo_vid).pack(side=tk.LEFT, padx=(0, 4))
        self.btn_pausa = tk.Button(self.frame_controles_video, text="Pausa", command=self._toggle_pausa, **estilo_vid)
        self.btn_pausa.pack(side=tk.LEFT, padx=4)
        tk.Button(self.frame_controles_video, text="Siguiente >|", command=self._siguiente, **estilo_vid).pack(side=tk.LEFT, padx=(4, 10))

        self.lbl_tiempo = tk.Label(self.frame_controles_video, text="00:00 / 00:00",
                                   bg="#1e1e1e", fg="#bbbbbb", font=("Segoe UI", 9))
        self.lbl_tiempo.pack(side=tk.RIGHT, padx=(10, 0))

        self.barra_progreso = tk.Canvas(self.frame_controles_video, height=10, bg="#3e3e42",
                                        highlightthickness=0, cursor="hand2")
        self.barra_progreso.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.barra_progreso.bind("<Button-1>", self._click_barra_video)
        self.barra_progreso.bind("<B1-Motion>", self._click_barra_video)

        self.lbl_imagen = tk.Label(self.root, bg="#000000",
                                   text="Presiona 'Subir Foto/Video' o 'Camara (Foto/Video)'",
                                   fg="#bbbbbb", font=("Segoe UI", 14))
        self.lbl_imagen.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

    def _formato_tiempo(self, segundos):
        segundos = max(0, int(segundos))
        return f"{segundos // 60:02d}:{segundos % 60:02d}"

    def _actualizar_barra_progreso(self, frame_actual):
        w = max(1, self.barra_progreso.winfo_width())
        ratio = min(1.0, max(0.0, frame_actual / max(1, self.total_frames_video - 1)))
        self.barra_progreso.delete("all")
        self.barra_progreso.create_rectangle(0, 0, int(w * ratio), 10, fill="#0e639c", outline="")

        seg_actual = frame_actual / max(1.0, self.fps_video)
        seg_total = self.total_frames_video / max(1.0, self.fps_video)
        self.lbl_tiempo.config(text=f"{self._formato_tiempo(seg_actual)} / {self._formato_tiempo(seg_total)}")

    def _saltar_a_frame(self, pos):
        if self.cap_video is None:
            return
        self.frame_pausado_mej = None
        pos = max(0, min(self.total_frames_video - 1, int(pos)))
        self.cap_video.set(cv2.CAP_PROP_POS_FRAMES, pos)
        ret, frame = self.cap_video.read()
        if ret:
            self.ultimo_frame_video = frame
            self._actualizar_barra_progreso(pos)
            if self.pausado:
                self._mostrar_frame_video_pausado()
            else:
                if self.usar_mejora:
                    blur = cv2.GaussianBlur(frame, (0, 0), 0.8)
                    frame = cv2.addWeighted(frame, 1.15, blur, -0.15, 0)
                self._mostrar_frame_bgr(frame)

    def _click_barra_video(self, event):
        if self.cap_video is None:
            return
        w = max(1, self.barra_progreso.winfo_width())
        ratio = max(0.0, min(1.0, event.x / w))
        self._saltar_a_frame(int(ratio * (self.total_frames_video - 1)))

    def _guardar_registro(self):
        datos = [{
            'id': it['id'],
            'nombre': it['nombre'],
            'tipo': it['tipo'],
            'descripcion': it['descripcion'],
            'ruta_orig': it['ruta_orig'],
            'ruta_mej': it.get('ruta_mej')
        } for it in self.elementos]
        with open(self.ruta_registro, 'w', encoding='utf-8') as f:
            json.dump(datos, f, ensure_ascii=False, indent=4)

    def _cargar_persistencia(self):
        if not os.path.exists(self.ruta_registro):
            return
        with open(self.ruta_registro, 'r', encoding='utf-8') as f:
            datos = json.load(f)

        for reg in datos:
            if not os.path.exists(reg['ruta_orig']):
                continue
            item = dict(reg)
            if item['tipo'] == 'imagen':
                buf_o = np.fromfile(item['ruta_orig'], dtype=np.uint8)
                item['img_orig'] = cv2.imdecode(buf_o, cv2.IMREAD_COLOR)
                if item.get('ruta_mej') and os.path.exists(item['ruta_mej']):
                    buf_m = np.fromfile(item['ruta_mej'], dtype=np.uint8)
                    item['img_mej'] = cv2.imdecode(buf_m, cv2.IMREAD_COLOR)
                else:
                    item['img_mej'] = item['img_orig']
            self.elementos.append(item)

    def _detener_reproduccion(self):
        self.token_vista += 1
        self.ultimo_frame_video = None
        self.frame_pausado_mej = None
        self.frame_controles_video.pack_forget()
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        if self.cap_video is not None:
            self.cap_video.release()
            self.cap_video = None

    def _detener_camara(self):
        self.camara_activa = False
        self.grabando_video = False
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
        self.btn_capturar.pack_forget()
        self.btn_grabar.pack_forget()
        self.btn_grabar.config(text="Grabar Video", bg="#d97706")
        self.btn_camara.config(text="Camara (Foto/Video)", bg="#0e639c")
        if self.cap_camara is not None:
            self.cap_camara.release()
            self.cap_camara = None

    def _mostrar_frame_bgr(self, frame_bgr):
        w_disp = max(300, self.lbl_imagen.winfo_width())
        h_disp = max(200, self.lbl_imagen.winfo_height())
        h, w = frame_bgr.shape[:2]
        escala = min(w_disp / w, h_disp / h)
        nw, nh = max(1, int(w * escala)), max(1, int(h * escala))

        redim = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(redim, cv2.COLOR_BGR2RGB)
        img_tk = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.photo_ref = img_tk
        self.lbl_imagen.config(image=img_tk, text="")

    def _mejorar_con_contraste(self, img_bgr):
        limpia = cv2.fastNlMeansDenoisingColored(img_bgr, None, h=6, hColor=8, templateWindowSize=7, searchWindowSize=21)
        return self.mejorador.mejorar_frame(limpia)

    def _mostrar_frame_video_pausado(self):
        if self.ultimo_frame_video is None:
            return
        orig = self.ultimo_frame_video

        if not self.usar_mejora and not self.modo_comparar:
            self._mostrar_frame_bgr(orig)
            self.lbl_estado.config(text="Video pausado | Original OFF")
            return

        if self.frame_pausado_mej is not None:
            mej = self.frame_pausado_mej
            if self.modo_comparar:
                h, w = mej.shape[:2]
                orig_lbl = cv2.resize(orig, (w, h), interpolation=cv2.INTER_LINEAR)
                mej_lbl = mej.copy()
                cv2.putText(orig_lbl, "ORIGINAL", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                cv2.putText(mej_lbl, "MEJORADA (Swin2SR)", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                self._mostrar_frame_bgr(np.hstack((orig_lbl, mej_lbl)))
                self.lbl_estado.config(text="Video pausado | Comparacion (Original vs Swin2SR)")
            else:
                self._mostrar_frame_bgr(mej)
                self.lbl_estado.config(text="Video pausado | Mejorado con Swin2SR")
            return

        # Si aún no está calculado Swin2SR para este frame pausado, lo corre en segundo plano
        frame_copia = orig.copy()
        token = self.token_vista
        self.lbl_estado.config(text="Mejorando frame pausado con Swin2SR...")

        def mejorar_pausado():
            limpia = cv2.fastNlMeansDenoisingColored(frame_copia, None, h=5, hColor=7, templateWindowSize=7, searchWindowSize=21)
            frame_mej = self.mejorador.mejorar_frame(limpia, max_lado=360)

            def aplicar():
                if self.pausado and self.token_vista == token and not self.cerrando:
                    self.frame_pausado_mej = frame_mej
                    self._mostrar_frame_video_pausado()
            self.root.after(0, aplicar)

        threading.Thread(target=mejorar_pausado, daemon=True).start()

    def _procesar_lote_en_hilo(self, tareas):
        total = len(tareas)

        def mostrar_espera(indice, nombre, paso):
            if self.cerrando:
                return
            self.photo_ref = None
            self.lbl_imagen.config(
                image="",
                text=f"Procesando con IA ({indice}/{total}): {nombre}\n\n"
                     f"{paso}\n\n"
                     "Por favor espera a que termine la ejecucion...",
                fg="#9cdcfe",
                font=("Segoe UI", 14, "bold")
            )
            self.lbl_estado.config(text=f"Ejecutando modelos en segundo plano ({indice}/{total})...")
            self.lbl_desc.config(text="Vision (BLIP): Esperando resultado...")

        def trabajador():
            try:
                for i, (tipo, datos_o_ruta, nombre) in enumerate(tareas, start=1):
                    if self.cerrando:
                        return

                    if tipo == 'imagen':
                        img_bgr = datos_o_ruta
                        self.root.after(0, lambda idx=i, n=nombre: mostrar_espera(
                            idx, n, "Paso 1/2: Analizando imagen con BLIP..."
                        ))
                        descripcion = self.descriptor.describir_frame(img_bgr)

                        self.root.after(0, lambda idx=i, n=nombre: mostrar_espera(
                            idx, n, "Paso 2/2: Limpiando ruido y mejorando con Swin2SR..."
                        ))
                        img_mej = self._mejorar_con_contraste(img_bgr)

                        uid = str(int(time.time() * 1000))
                        ruta_orig = os.path.join(self.carpeta_galeria, f"{uid}_orig_{nombre}.png")
                        ruta_mej = os.path.join(self.carpeta_galeria, f"{uid}_mej_{nombre}.png")
                        cv2.imencode('.png', img_bgr)[1].tofile(ruta_orig)
                        cv2.imencode('.png', img_mej)[1].tofile(ruta_mej)

                        item = {
                            'id': uid,
                            'nombre': nombre,
                            'tipo': 'imagen',
                            'descripcion': descripcion,
                            'ruta_orig': ruta_orig,
                            'ruta_mej': ruta_mej,
                            'img_orig': img_bgr,
                            'img_mej': img_mej
                        }
                    else:
                        ruta = datos_o_ruta
                        self.root.after(0, lambda idx=i, n=nombre: mostrar_espera(
                            idx, n, "Analizando video con BLIP..."
                        ))
                        descripcion = self.descriptor.describir_video(ruta)
                        uid = str(int(time.time() * 1000))
                        ruta_dest = os.path.join(self.carpeta_galeria, f"{uid}_{nombre}")
                        if os.path.dirname(os.path.abspath(ruta)) != os.path.abspath(self.carpeta_galeria):
                            shutil.copy2(ruta, ruta_dest)
                        else:
                            ruta_dest = ruta

                        item = {
                            'id': uid,
                            'nombre': nombre,
                            'tipo': 'video',
                            'descripcion': descripcion,
                            'ruta_orig': ruta_dest,
                            'ruta_mej': None
                        }

                    def agregar(nuevo=item):
                        self.elementos.append(nuevo)
                        self.indice_actual = len(self.elementos) - 1
                        self._guardar_registro()

                    self.root.after(0, agregar)
            finally:
                def finalizar():
                    self.procesando = False
                    self._mostrar_actual()
                self.root.after(0, finalizar)

        self.procesando = True
        mostrar_espera(1, tareas[0][2], "Iniciando modelos de IA...")
        threading.Thread(target=trabajador, daemon=True).start()

    def _subir_multimedia(self):
        if self.procesando:
            return
        self._detener_camara()
        self._detener_reproduccion()

        rutas = filedialog.askopenfilenames(
            title="Selecciona foto(s) o video(s)",
            filetypes=[
                ("Multimedia", "*.jpg *.jpeg *.png *.bmp *.webp *.mp4 *.avi *.mov *.mkv"),
                ("Todos", "*.*")
            ]
        )
        if not rutas:
            self._mostrar_actual()
            return

        tareas = []
        for ruta in rutas:
            nombre = os.path.basename(ruta)
            ext = os.path.splitext(nombre)[1].lower()
            if ext in EXT_IMAGENES:
                buf = np.fromfile(ruta, dtype=np.uint8)
                img_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if img_bgr is not None:
                    tareas.append(('imagen', img_bgr, nombre))
            elif ext in EXT_VIDEOS:
                tareas.append(('video', ruta, nombre))

        if tareas:
            self._procesar_lote_en_hilo(tareas)
        else:
            self._mostrar_actual()

    def _borrar_actual(self):
        if not self.elementos or self.camara_activa or self.procesando:
            return
        self._detener_reproduccion()

        item = self.elementos.pop(self.indice_actual)
        for clave in ('ruta_orig', 'ruta_mej'):
            ruta = item.get(clave)
            if ruta and os.path.exists(ruta):
                os.remove(ruta)

        self._guardar_registro()
        self.indice_actual = min(self.indice_actual, len(self.elementos) - 1) if self.elementos else 0
        self._mostrar_actual()

    def _toggle_camara(self):
        if self.procesando:
            return
        if self.camara_activa:
            self._detener_camara()
            self._mostrar_actual()
            return

        self._detener_reproduccion()
        self.cap_camara = cv2.VideoCapture(0)
        if not self.cap_camara.isOpened():
            self.lbl_estado.config(text="No se pudo abrir la camara web.")
            return

        self.camara_activa = True
        self.btn_camara.config(text="Cancelar", bg="#a1260d")
        self.btn_capturar.pack(side=tk.LEFT, padx=3, after=self.btn_camara)
        self.btn_grabar.pack(side=tk.LEFT, padx=3, after=self.btn_capturar)
        self.lbl_estado.config(text="Camara en vivo: elige 'Capturar Foto' o 'Grabar Video'")
        self._loop_camara()

    def _loop_camara(self):
        if not self.camara_activa or self.cap_camara is None:
            return
        ret, frame = self.cap_camara.read()
        if ret:
            frame = cv2.flip(frame, 1)
            self.ultimo_frame_cam = frame
            if self.grabando_video and self.video_writer is not None:
                self.video_writer.write(frame)
                preview = frame.copy()
                cv2.circle(preview, (25, 25), 10, (0, 0, 255), -1)
                cv2.putText(preview, "REC", (42, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                self._mostrar_frame_bgr(preview)
            else:
                self._mostrar_frame_bgr(frame)
        self.after_id = self.root.after(30, self._loop_camara)

    def _capturar_foto(self):
        if self.ultimo_frame_cam is None or self.procesando or self.grabando_video:
            return
        foto = self.ultimo_frame_cam.copy()
        self._detener_camara()
        self._detener_reproduccion()
        nombre = f"camara_{len(self.elementos) + 1}.png"
        self._procesar_lote_en_hilo([('imagen', foto, nombre)])

    def _toggle_grabacion(self):
        if not self.camara_activa or self.ultimo_frame_cam is None or self.procesando:
            return

        if not self.grabando_video:
            h, w = self.ultimo_frame_cam.shape[:2]
            uid = str(int(time.time() * 1000))
            self.nombre_video_grabado = f"video_camara_{len(self.elementos) + 1}.mp4"
            self.ruta_video_grabado = os.path.join(self.carpeta_galeria, f"{uid}_{self.nombre_video_grabado}")
            self.video_writer = cv2.VideoWriter(
                self.ruta_video_grabado, cv2.VideoWriter_fourcc(*'mp4v'), 20.0, (w, h)
            )
            self.grabando_video = True
            self.btn_grabar.config(text="Detener Video", bg="#dc2626")
            self.lbl_estado.config(text="Grabando video... presiona 'Detener Video' al terminar")
        else:
            ruta = self.ruta_video_grabado
            nombre = self.nombre_video_grabado
            self._detener_camara()
            self._detener_reproduccion()
            self._procesar_lote_en_hilo([('video', ruta, nombre)])

    def _iniciar_vision_video_en_vivo(self, token):
        def trabajador_video():
            while not self.cerrando and self.token_vista == token and self.cap_video is not None:
                if not self.pausado and self.ultimo_frame_video is not None:
                    frame_copia = self.ultimo_frame_video.copy()
                    desc = self.descriptor.describir_frame(frame_copia)
                    if self.token_vista == token and not self.cerrando:
                        self.root.after(0, lambda d=desc: self.lbl_desc.config(text=f"Vision en vivo (BLIP): {d}"))
                time.sleep(2.0)

        threading.Thread(target=trabajador_video, daemon=True).start()

    def _mostrar_actual(self):
        self._detener_reproduccion()
        if not self.elementos:
            self.photo_ref = None
            self.lbl_imagen.config(image="", text="Presiona 'Subir Foto/Video' o 'Camara (Foto/Video)'")
            self.lbl_estado.config(text="Galeria vacia")
            self.lbl_desc.config(text="Vision (BLIP): Sin multimedia cargada")
            return

        item = self.elementos[self.indice_actual]
        self.lbl_desc.config(text=f"Vision (BLIP): {item['descripcion']}")

        if item['tipo'] == 'imagen':
            orig = item['img_orig']
            mej = item['img_mej']

            if self.modo_comparar:
                h, w = mej.shape[:2]
                orig_lbl = cv2.resize(orig, (w, h), interpolation=cv2.INTER_LINEAR)
                mej_lbl = mej.copy()
                cv2.putText(orig_lbl, "ORIGINAL", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                cv2.putText(mej_lbl, "MEJORADA (Swin2SR)", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                frame = np.hstack((orig_lbl, mej_lbl))
                modo = "Comparacion (Original vs Swin2SR)"
            else:
                frame = mej if self.usar_mejora else orig
                modo = "Mejora Swin2SR ON" if self.usar_mejora else "Original OFF"

            self.lbl_estado.config(text=f"[{self.indice_actual + 1}/{len(self.elementos)}] {item['nombre']}  |  {modo}")
            self._mostrar_frame_bgr(frame)

        elif item['tipo'] == 'video':
            self.pausado = False
            self.btn_pausa.config(text="Pausa")
            self.cap_video = cv2.VideoCapture(item['ruta_orig'])
            self.total_frames_video = max(1, int(self.cap_video.get(cv2.CAP_PROP_FRAME_COUNT)))
            self.fps_video = self.cap_video.get(cv2.CAP_PROP_FPS) or 25.0
            self.frame_controles_video.pack(fill=tk.X, pady=(6, 0))

            self.lbl_estado.config(text=f"[{self.indice_actual + 1}/{len(self.elementos)}] Video: {item['nombre']} (analizando en vivo)")
            self._iniciar_vision_video_en_vivo(self.token_vista)
            self._loop_video()

    def _loop_video(self):
        if self.cap_video is None or not self.elementos:
            return
        t_inicio = time.time()

        if not self.pausado:
            self.frame_pausado_mej = None
            ret, frame = self.cap_video.read()
            if not ret:
                self.cap_video.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self.cap_video.read()
            if ret:
                pos_actual = int(self.cap_video.get(cv2.CAP_PROP_POS_FRAMES))
                self._actualizar_barra_progreso(pos_actual)

                self.ultimo_frame_video = frame
                if self.usar_mejora:
                    blur = cv2.GaussianBlur(frame, (0, 0), 0.8)
                    frame = cv2.addWeighted(frame, 1.15, blur, -0.15, 0)
                self._mostrar_frame_bgr(frame)

        objetivo_ms = 1000.0 / max(1.0, min(self.fps_video, 30.0))
        transcurrido_ms = (time.time() - t_inicio) * 1000.0
        espera = max(12, int(objetivo_ms - transcurrido_ms))
        self.after_id = self.root.after(espera, self._loop_video)

    def _anterior(self):
        if self.elementos and not self.camara_activa and not self.procesando:
            self.indice_actual = (self.indice_actual - 1) % len(self.elementos)
            self._mostrar_actual()

    def _siguiente(self):
        if self.elementos and not self.camara_activa and not self.procesando:
            self.indice_actual = (self.indice_actual + 1) % len(self.elementos)
            self._mostrar_actual()

    def _toggle_mejora(self):
        self.usar_mejora = not self.usar_mejora
        self.btn_mejora.config(text=f"Mejora IA: {'ON' if self.usar_mejora else 'OFF'}")
        if self.camara_activa or self.procesando or not self.elementos:
            return
        if self.cap_video is not None:
            if self.pausado:
                self._mostrar_frame_video_pausado()
        else:
            self._mostrar_actual()

    def _toggle_comparar(self):
        self.modo_comparar = not self.modo_comparar
        self.btn_comparar.config(text=f"Comparar: {'ON' if self.modo_comparar else 'OFF'}")
        if self.camara_activa or self.procesando or not self.elementos:
            return
        if self.cap_video is not None:
            if self.pausado:
                self._mostrar_frame_video_pausado()
        else:
            self._mostrar_actual()

    def _toggle_pausa(self):
        if self.procesando:
            return
        self.pausado = not self.pausado
        self.btn_pausa.config(text="Reanudar" if self.pausado else "Pausa")
        if self.pausado and self.cap_video is not None:
            self._mostrar_frame_video_pausado()

    def _cerrar(self):
        self.cerrando = True
        self._detener_camara()
        self._detener_reproduccion()
        self.root.destroy()

    def ejecutar(self):
        self.root.mainloop()