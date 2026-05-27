from ultralytics import YOLO
from gtts import gTTS
import pygame
import cv2
import os
import sys
import time
import tempfile
import shutil
import threading

MODELO          = r'c:/Users/penah/OneDrive/Escritorio/DATASET/mejor_modelo.pt'
CONFIANZA       = 0.60   # umbral para dibujar bounding box
CONFIANZA_AUDIO = 0.80   # umbral para activar alerta de voz
VENTANA_W       = 740    # ancho máximo de la ventana
VENTANA_H       = 740    # alto máximo de la ventana

# Fuente: cámara por defecto, o pasa argumento:
#   python tiempo_real.py              → cámara
#   python tiempo_real.py video.mp4    → archivo de video
#   python tiempo_real.py prueba/      → carpeta de fotos
FUENTE = sys.argv[1] if len(sys.argv) > 1 else 0

# Umbrales de proximidad (área del bbox / área del frame)
UMBRAL_CERCANA = 0.02    # >= 2%    → cercana (< ~5 m)
UMBRAL_MEDIA   = 0.0025  # >= 0.25% → media  (5–14 m)  /  < 0.25% → lejana (> ~14 m)

ALERTAS_LEJANA = {
    "ceda el paso":          "Ceda el paso, a lo lejos",
    "disco pare":            "Disco pare, a lo lejos",
    "lomo de toro":          "Lomo de toro, a lo lejos",
    "no virar der":          "No virar derecha, a lo lejos",
    "no virar izq":          "No virar izquierda, a lo lejos",
    "paso peatonal":         "Paso peatonal, a lo lejos",
    "prohibido estacionar":  "Prohibido estacionar, a lo lejos",
}

ALERTAS_MEDIA = {
    "ceda el paso":          "Ceda el paso, próximo",
    "disco pare":            "Disco pare, próximo",
    "lomo de toro":          "Lomo de toro, próximo",
    "no virar der":          "No virar derecha, próximo",
    "no virar izq":          "No virar izquierda, próximo",
    "paso peatonal":         "Paso peatonal, próximo",
    "prohibido estacionar":  "Prohibido estacionar, próximo",
}

ALERTAS_CERCANA = {
    "ceda el paso":          "Ceda el paso, cercano",
    "disco pare":            "Disco pare, cercano",
    "lomo de toro":          "Lomo de toro, cercano",
    "no virar der":          "No virar derecha, cercano",
    "no virar izq":          "No virar izquierda, cercano",
    "paso peatonal":         "Paso peatonal, cercano",
    "prohibido estacionar":  "Prohibido estacionar, cercano",
}

COLORES = {
    "ceda el paso":         (0, 255, 255),
    "disco pare":           (0, 0, 255),
    "lomo de toro":         (0, 165, 255),
    "no virar der":         (255, 0, 0),
    "no virar izq":         (255, 0, 180),
    "paso peatonal":        (0, 255, 0),
    "prohibido estacionar": (180, 0, 255),
}


def estimar_proximidad(x1, y1, x2, y2, frame_w, frame_h):
    """Devuelve 'cercana', 'media' o 'lejana' según fracción del frame que ocupa el bbox."""
    ratio = ((x2 - x1) * (y2 - y1)) / (frame_w * frame_h)
    if ratio >= UMBRAL_CERCANA:
        return "cercana"
    elif ratio >= UMBRAL_MEDIA:
        return "media"
    return "lejana"


# ---------- pre-generar audios ----------
print("Generando audios...")
pygame.mixer.init()
audios  = {}
tmp_dir = tempfile.mkdtemp()
for nivel, tabla in [("lejana", ALERTAS_LEJANA), ("media", ALERTAS_MEDIA), ("cercana", ALERTAS_CERCANA)]:
    for clase, texto in tabla.items():
        path = os.path.join(tmp_dir, f"{clase}_{nivel}.mp3")
        gTTS(texto, lang='es').save(path)
        audios[(clase, nivel)] = pygame.mixer.Sound(path)
print("Audios listos.\n")

# ---------- cargar modelo ----------
modelo = YOLO(MODELO)

# ---------- detectar si es carpeta de fotos ----------
es_carpeta = isinstance(FUENTE, str) and os.path.isdir(FUENTE)

if es_carpeta:
    # Modo fotos — sin estimación de proximidad (imágenes estáticas)
    extensiones = ('.jpg', '.jpeg', '.png', '.webp')
    imagenes = sorted([os.path.join(FUENTE, f) for f in os.listdir(FUENTE)
                       if f.lower().endswith(extensiones)])
    print(f"Modo fotos: {len(imagenes)} imágenes  (cualquier tecla = siguiente | Q = salir)\n")

    for img_path in imagenes:
        frame = cv2.imread(img_path)
        if frame is None:
            continue

        resultados = modelo.predict(frame, conf=CONFIANZA, verbose=False)
        clases_frame = set()

        for r in resultados:
            for box in r.boxes:
                clase = modelo.names[int(box.cls)]
                conf  = float(box.conf)
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                color = COLORES.get(clase, (255, 255, 255))
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                etiqueta = f"{clase} {conf:.0%}"
                (tw, th), _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
                cv2.putText(frame, etiqueta, (x1 + 2, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                if conf >= CONFIANZA_AUDIO:
                    clases_frame.add(clase)

        if clases_frame and not pygame.mixer.music.get_busy():
            texto_alerta = ". ".join(ALERTAS_CERCANA[c] for c in clases_frame if c in ALERTAS_CERCANA)
            tmp = os.path.join(tmp_dir, "_alerta.mp3")
            pygame.mixer.music.unload()
            gTTS(texto_alerta, lang='es').save(tmp)
            pygame.mixer.music.load(tmp)
            pygame.mixer.music.play()

        nombre = os.path.basename(img_path)
        cv2.imshow(f"Fotos — {nombre}  |  cualquier tecla = siguiente | Q = salir", frame)
        key = cv2.waitKey(0) & 0xFF
        if key == ord('q'):
            break

else:
    # Modo video o cámara — CON estimación de proximidad
    cap = cv2.VideoCapture(FUENTE)
    if not cap.isOpened():
        print("ERROR: No se pudo abrir la fuente.")
        exit()

    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30
    delay_ms  = max(1, int(1000 / fps_video))

    modo = "Cámara" if FUENTE == 0 else f"Video: {os.path.basename(str(FUENTE))}"
    print(f"Modo {modo}  (Q para salir)\n")

    # Preparar grabación (solo en modo archivo, no cámara)
    writer        = None
    nombre_salida = None

    if FUENTE != 0:
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        escala_out = min(VENTANA_W / orig_w, VENTANA_H / orig_h)
        out_w = int(orig_w * escala_out) if escala_out < 1 else orig_w
        out_h = int(orig_h * escala_out) if escala_out < 1 else orig_h
        nombre_salida = os.path.splitext(str(FUENTE))[0] + "_detectado.mp4"
        writer = cv2.VideoWriter(nombre_salida, cv2.VideoWriter_fourcc(*'mp4v'), fps_video, (out_w, out_h))
        print(f"Grabando — se guardará en: {nombre_salida}\n")

    # Estado compartido entre hilos
    ultimo_frame   = [None]
    frame_size     = [None]
    ultimas_boxes  = []
    lock           = threading.Lock()
    clases_activas = set()
    ultimo_audio   = {}
    COOLDOWN       = 10.0
    corriendo      = [True]

    def hilo_deteccion():
        while corriendo[0]:
            with lock:
                frame = ultimo_frame[0]
                fsize = frame_size[0]
            if frame is None or fsize is None:
                time.sleep(0.01)
                continue

            resultados = modelo.predict(frame, conf=CONFIANZA, verbose=False)
            boxes = []
            clases_frame = set()
            frame_w, frame_h = fsize

            for r in resultados:
                for box in r.boxes:
                    clase = modelo.names[int(box.cls)]
                    conf  = float(box.conf)
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    prox = estimar_proximidad(x1, y1, x2, y2, frame_w, frame_h)
                    boxes.append((clase, conf, x1, y1, x2, y2, prox))
                    if conf >= CONFIANZA_AUDIO:
                        clases_frame.add((clase, prox))

            with lock:
                ultimas_boxes.clear()
                ultimas_boxes.extend(boxes)

            ahora  = time.time()
            nuevas = {cp for cp in clases_frame - clases_activas
                      if ahora - ultimo_audio.get(cp[0], 0) >= COOLDOWN}

            if nuevas and not pygame.mixer.get_busy():
                prioridad = ([cp for cp in nuevas if cp[1] == "cercana"]
                             or [cp for cp in nuevas if cp[1] == "media"]
                             or list(nuevas))
                clase_prox = prioridad[0]
                key_audio  = (clase_prox[0], clase_prox[1])
                if key_audio in audios:
                    audios[key_audio].play()
                    for cp in nuevas:
                        ultimo_audio[cp[0]] = ahora

            clases_activas.clear()
            clases_activas.update(clases_frame)

    t = threading.Thread(target=hilo_deteccion, daemon=True)
    t.start()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        escala = min(VENTANA_W / w, VENTANA_H / h)
        if escala < 1:
            frame = cv2.resize(frame, (int(w * escala), int(h * escala)), interpolation=cv2.INTER_LINEAR)

        fh, fw = frame.shape[:2]
        with lock:
            ultimo_frame[0] = frame.copy()
            frame_size[0]   = (fw, fh)
            boxes = list(ultimas_boxes)

        for clase, conf, x1, y1, x2, y2, prox in boxes:
            color = COLORES.get(clase, (255, 255, 255))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            etiqueta = f"{clase} {conf:.0%} | {prox.upper()}"
            (tw, th), _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(frame, etiqueta, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        if writer is not None:
            writer.write(frame)

        cv2.imshow(f"Deteccion YOLOv8s — {modo}  |  Q para salir", frame)
        if cv2.waitKey(delay_ms) & 0xFF == ord('q'):
            break

    corriendo[0] = False
    cap.release()

    if writer is not None:
        writer.release()
        print(f"\nVideo guardado en: {nombre_salida}")

cv2.destroyAllWindows()
pygame.mixer.quit()
shutil.rmtree(tmp_dir, ignore_errors=True)
