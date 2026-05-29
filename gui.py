"""GUI principal del Sistema de Detección de Señales de Tránsito."""
import PySimpleGUI as sg
import cv2
import threading
import time
import os
import tempfile
import shutil
import numpy as np
from ultralytics import YOLO
import pygame
from gtts import gTTS

# ── Configuración ──────────────────────────────────────────────────────────────
MODELO_PATH    = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mejor_modelo.pt')
UMBRAL_CERCANA = 0.02    # >= 2%    → cercana (< ~5 m)
UMBRAL_MEDIA   = 0.0025  # >= 0.25% → media  (5–14 m)  /  < 0.25% → lejana (> ~14 m)
COOLDOWN       = 10.0
DISPLAY_W      = 720
DISPLAY_H      = 480

COLORES = {
    "ceda el paso":         (0, 255, 255),
    "disco pare":           (0, 0, 255),
    "lomo de toro":         (0, 165, 255),
    "no virar der":         (255, 0, 0),
    "no virar izq":         (255, 0, 180),
    "paso peatonal":        (0, 255, 0),
    "prohibido estacionar": (180, 0, 255),
}

ALERTAS = {
    "lejana": {
        "ceda el paso":         "Ceda el paso, a lo lejos",
        "disco pare":           "Disco pare, a lo lejos",
        "lomo de toro":         "Lomo de toro, a lo lejos",
        "no virar der":         "No virar derecha, a lo lejos",
        "no virar izq":         "No virar izquierda, a lo lejos",
        "paso peatonal":        "Paso peatonal, a lo lejos",
        "prohibido estacionar": "Prohibido estacionar, a lo lejos",
    },
    "media": {
        "ceda el paso":         "Ceda el paso, próximo",
        "disco pare":           "Disco pare, próximo",
        "lomo de toro":         "Lomo de toro, próximo",
        "no virar der":         "No virar derecha, próximo",
        "no virar izq":         "No virar izquierda, próximo",
        "paso peatonal":        "Paso peatonal, próximo",
        "prohibido estacionar": "Prohibido estacionar, próximo",
    },
    "cercana": {
        "ceda el paso":         "Ceda el paso, cercano",
        "disco pare":           "Disco pare, cercano",
        "lomo de toro":         "Lomo de toro, cercano",
        "no virar der":         "No virar derecha, cercano",
        "no virar izq":         "No virar izquierda, cercano",
        "paso peatonal":        "Paso peatonal, cercano",
        "prohibido estacionar": "Prohibido estacionar, cercano",
    },
}

# ── Utilidades ─────────────────────────────────────────────────────────────────
def estimar_proximidad(x1, y1, x2, y2, fw, fh):
    ratio = ((x2 - x1) * (y2 - y1)) / (fw * fh)
    if ratio >= UMBRAL_CERCANA:
        return "cercana"
    if ratio >= UMBRAL_MEDIA:
        return "media"
    return "lejana"

def frame_a_bytes(frame):
    h, w = frame.shape[:2]
    scale = min(DISPLAY_W / w, DISPLAY_H / h)
    if scale < 1:
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
    # Centrar en canvas negro
    canvas = np.zeros((DISPLAY_H, DISPLAY_W, 3), dtype=np.uint8)
    fh, fw = frame.shape[:2]
    y0 = (DISPLAY_H - fh) // 2
    x0 = (DISPLAY_W - fw) // 2
    canvas[y0:y0+fh, x0:x0+fw] = frame
    _, buf = cv2.imencode('.png', canvas, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return buf.tobytes()

def placeholder_bytes(texto="Selecciona una fuente de video"):
    img = np.zeros((DISPLAY_H, DISPLAY_W, 3), dtype=np.uint8)
    tw, _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0], None
    cv2.putText(img, texto,
                (DISPLAY_W // 2 - tw[0] // 2, DISPLAY_H // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 80, 80), 1)
    _, buf = cv2.imencode('.png', img)
    return buf.tobytes()

# ── Estado compartido ──────────────────────────────────────────────────────────
class Estado:
    def __init__(self):
        self.lock           = threading.Lock()
        self.ultimo_frame   = None
        self.frame_size     = None
        self.ultimas_boxes  = []
        self.log_detecciones = []
        self.clases_activas  = set()
        self.ultimo_audio    = {}
        self.corriendo       = False
        self.pausado         = False
        self.cap             = None
        self.fps_video       = 30.0
        self.total_frames    = 0
        self.es_camara       = True
        self.conf_vis        = 0.60
        self.conf_audio      = 0.80
        self._t_ultimo_frame = 0.0

estado = Estado()

# ── Audio y modelo ─────────────────────────────────────────────────────────────
pygame.mixer.init()
audios       = {}
tmp_dir      = tempfile.mkdtemp()
modelo       = None
carga_estado = {'paso': 'Iniciando...', 'progreso': 0}

def inicializar_sistema():
    global modelo, audios
    carga_estado['paso']     = 'Cargando modelo YOLOv8s...'
    carga_estado['progreso'] = 10
    modelo = YOLO(MODELO_PATH)

    total  = sum(len(t) for t in ALERTAS.values())
    hecho  = 0
    carga_estado['paso'] = 'Generando audios de voz...'
    for nivel, tabla in ALERTAS.items():
        for clase, texto in tabla.items():
            path = os.path.join(tmp_dir, f"{clase}_{nivel}.mp3")
            gTTS(texto, lang='es').save(path)
            audios[(clase, nivel)] = pygame.mixer.Sound(path)
            hecho += 1
            carga_estado['progreso'] = 10 + int(hecho / total * 85)

    carga_estado['paso']     = 'Listo'
    carga_estado['progreso'] = 100

# ── Hilo de detección ──────────────────────────────────────────────────────────
def hilo_deteccion():
    while estado.corriendo:
        if estado.pausado:
            time.sleep(0.05)
            continue

        with estado.lock:
            frame = estado.ultimo_frame
            fsize = estado.frame_size
            conf_vis   = estado.conf_vis
            conf_audio = estado.conf_audio

        if frame is None or fsize is None:
            time.sleep(0.01)
            continue

        resultados = modelo.predict(frame, conf=conf_vis, verbose=False)
        boxes        = []
        clases_frame = set()
        fw, fh       = fsize

        for r in resultados:
            for box in r.boxes:
                clase = modelo.names[int(box.cls)]
                conf  = float(box.conf)
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                prox = estimar_proximidad(x1, y1, x2, y2, fw, fh)
                boxes.append((clase, conf, x1, y1, x2, y2, prox))
                if conf >= conf_audio:
                    clases_frame.add((clase, prox))

        log = [f"• {c}  {cf:.0%}  {p.upper()}" for c, cf, *_, p in boxes] if boxes else ["— sin detección —"]

        with estado.lock:
            estado.ultimas_boxes.clear()
            estado.ultimas_boxes.extend(boxes)
            estado.log_detecciones = log

        ahora  = time.time()
        nuevas = {cp for cp in clases_frame - estado.clases_activas
                  if ahora - estado.ultimo_audio.get(cp[0], 0) >= COOLDOWN}

        if nuevas and not pygame.mixer.get_busy():
            prioridad = (
                [cp for cp in nuevas if cp[1] == "cercana"]
                or [cp for cp in nuevas if cp[1] == "media"]
                or list(nuevas)
            )
            cp  = prioridad[0]
            key = (cp[0], cp[1])
            if key in audios:
                audios[key].play()
                for cp2 in nuevas:
                    estado.ultimo_audio[cp2[0]] = ahora

        with estado.lock:
            estado.clases_activas.clear()
            estado.clases_activas.update(clases_frame)

# ── Layout ─────────────────────────────────────────────────────────────────────
sg.theme('DarkGrey13')
FONT_T = ('Helvetica', 13, 'bold')
FONT_L = ('Helvetica', 10)
FONT_M = ('Courier New', 9)
BTN_W  = 18

PLACEHOLDER = placeholder_bytes()

panel_izq = [
    [sg.Text('Sistema de Detección', font=FONT_T, justification='center', expand_x=True)],
    [sg.Text('Señales de Tránsito — Chile', font=('Helvetica', 9), justification='center',
             expand_x=True, text_color='#aaaaaa')],
    [sg.HorizontalSeparator(pad=(0, 8))],

    # Fuente
    [sg.Text('Fuente de entrada', font=FONT_L)],
    [sg.Button('  Iniciar Cámara  ', key='-CAMARA-', size=(BTN_W, 1),
               button_color=('white', '#2d6a4f'))],
    [sg.Button('  Cargar Video...  ', key='-VIDEO-', size=(BTN_W, 1),
               button_color=('white', '#1d3557'))],
    [sg.Button('  Detener  ', key='-DETENER-', size=(BTN_W, 1),
               button_color=('white', '#c1121f'), disabled=True)],
    [sg.HorizontalSeparator(pad=(0, 8))],

    # Umbrales
    [sg.Text('Umbral detección visual', font=FONT_L)],
    [sg.Slider((0.30, 0.95), default_value=0.60, resolution=0.05,
               orientation='h', size=(BTN_W, 15), key='-CONF-', enable_events=True)],
    [sg.Text('Umbral activación audio', font=FONT_L)],
    [sg.Slider((0.30, 0.95), default_value=0.80, resolution=0.05,
               orientation='h', size=(BTN_W, 15), key='-CONF-AUDIO-', enable_events=True)],
    [sg.HorizontalSeparator(pad=(0, 8))],

    # Log de detecciones
    [sg.Text('Detecciones activas', font=FONT_L)],
    [sg.Multiline('— sin detección —', key='-LOG-', size=(22, 10),
                  font=FONT_M, disabled=True, background_color='#111111',
                  text_color='#00e676', no_scrollbar=False)],
    [sg.HorizontalSeparator(pad=(0, 8))],
    [sg.Text('', key='-FPS-', font=FONT_M, size=(22, 1), text_color='#aaaaaa')],
]

panel_der = [
    [sg.Image(data=PLACEHOLDER, key='-IMAGEN-', size=(DISPLAY_W, DISPLAY_H))],

    # Controles de reproducción
    [
        sg.Button('⏮', key='-INICIO-',    disabled=True, size=(4, 1)),
        sg.Button('⏪ −10s', key='-ATRAS-',    disabled=True, size=(8, 1)),
        sg.Button('⏸  Pausa', key='-PAUSA-',    disabled=True, size=(10, 1)),
        sg.Button('⏩ +10s', key='-ADELANTE-', disabled=True, size=(8, 1)),
        sg.Button('🔁 Repetir', key='-REPETIR-', disabled=True, size=(10, 1),
                  button_color=('white', '#555555')),
    ],
    [sg.Slider((0, 1000), default_value=0, orientation='h',
               size=(66, 15), key='-SEEK-', enable_events=True,
               disabled=True, disable_number_display=True)],
    [sg.Text('Estado: Iniciando sistema...', key='-STATUS-',
             font=FONT_M, size=(70, 1), text_color='#aaaaaa')],
]

layout = [
    [
        sg.Column(panel_izq, vertical_alignment='top', pad=(10, 10)),
        sg.VerticalSeparator(),
        sg.Column(panel_der, pad=(10, 10)),
    ]
]

# ── Imagen del splash ──────────────────────────────────────────────────────────
def _generar_header_splash():
    import math
    W, H = 460, 120
    img  = np.full((H, W, 3), (15, 15, 15), dtype=np.uint8)

    # Octágono PARE
    cx, cy, r = 62, 60, 42
    pts = np.array([
        [int(cx + r * math.cos(math.pi/8 + i * math.pi/4)),
         int(cy + r * math.sin(math.pi/8 + i * math.pi/4))]
        for i in range(8)
    ], dtype=np.int32)
    cv2.fillPoly(img, [pts], (30, 30, 180))
    cv2.polylines(img, [pts], True, (220, 220, 220), 2)
    cv2.putText(img, 'PARE', (cx - 24, cy + 7),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    # Línea vertical separadora
    cv2.line(img, (118, 15), (118, H - 15), (50, 50, 50), 1)

    # Textos
    cv2.putText(img, 'Deteccion de Senales de Transito',
                (130, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (230, 230, 230), 1)
    cv2.putText(img, 'Univ. Autonoma de Chile  -  Sede Talca',
                (130, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1)
    cv2.putText(img, 'YOLOv8s  |  Python  |  OpenCV',
                (130, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 180, 100), 1)

    _, buf = cv2.imencode('.png', img)
    return buf.tobytes()

# ── Splash screen ──────────────────────────────────────────────────────────────
t_init = threading.Thread(target=inicializar_sistema, daemon=True)
t_init.start()

SPLASH_BG = '#0f0f0f'
splash_layout = [
    [sg.Image(data=_generar_header_splash())],
    [sg.HorizontalSeparator(pad=(0, 6), color='#333333')],
    [sg.Text('Iniciando...', key='-SPLASH-PASO-',
             font=('Courier New', 9), justification='center',
             expand_x=True, text_color='#00e676',
             background_color=SPLASH_BG)],
    [sg.ProgressBar(100, orientation='h', size=(44, 14),
                    key='-SPLASH-BARRA-',
                    bar_color=('#00e676', '#1e1e1e'))],
    [sg.Text('0 %', key='-SPLASH-PCT-',
             font=('Courier New', 8), justification='center',
             expand_x=True, text_color='#444444',
             background_color=SPLASH_BG)],
    [sg.Text('', size=(1, 1), background_color=SPLASH_BG)],
]

splash = sg.Window(
    '',
    splash_layout,
    no_titlebar=True,
    keep_on_top=True,
    finalize=True,
    background_color=SPLASH_BG,
    element_justification='center',
    element_padding=(6, 3),
)

while t_init.is_alive():
    ev, _ = splash.read(timeout=100)
    if ev == sg.WIN_CLOSED:
        splash.close()
        pygame.mixer.quit()
        shutil.rmtree(tmp_dir, ignore_errors=True)
        exit()
    pct  = carga_estado['progreso']
    paso = carga_estado['paso']
    splash['-SPLASH-PASO-'].update(paso)
    splash['-SPLASH-BARRA-'].update(pct)
    splash['-SPLASH-PCT-'].update(f'{pct} %')

splash.close()

# ── Ventana principal ──────────────────────────────────────────────────────────
window = sg.Window(
    'Detección de Señales de Tránsito — YOLOv8s',
    layout,
    finalize=True,
    resizable=False,
)

# ── Variables del bucle principal ──────────────────────────────────────────────
t_det      = None
fps_count  = 0
fps_actual = 0
t_fps      = time.time()

def iniciar_captura(fuente, es_camara):
    estado.corriendo = False
    time.sleep(0.15)

    cap = cv2.VideoCapture(fuente)
    if not cap.isOpened():
        return None

    estado.cap          = cap
    estado.es_camara    = es_camara
    estado.fps_video    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    estado.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not es_camara else 0
    estado.corriendo         = True
    estado.pausado           = False
    estado._t_ultimo_frame   = time.time()

    with estado.lock:
        estado.ultimas_boxes.clear()
        estado.ultimo_frame   = None
        estado.log_detecciones = []

    return threading.Thread(target=hilo_deteccion, daemon=True)

def detener_todo():
    estado.corriendo = False
    estado.pausado   = False
    if estado.cap:
        estado.cap.release()
        estado.cap = None
    with estado.lock:
        estado.ultimas_boxes.clear()
        estado.ultimo_frame    = None
        estado.log_detecciones = []

# ── Bucle principal ────────────────────────────────────────────────────────────
while True:
    event, values = window.read(timeout=10)

    if event in (sg.WIN_CLOSED, None):
        break

    # Actualizar umbrales en tiempo real
    if event in ('-CONF-', '-CONF-AUDIO-'):
        estado.conf_vis   = values['-CONF-']
        estado.conf_audio = values['-CONF-AUDIO-']

    # ── Iniciar cámara ─────────────────────────────────────────────────────────
    if event == '-CAMARA-':
        t_det = iniciar_captura(0, es_camara=True)
        if t_det is None:
            sg.popup_error('No se encontró cámara.', title='Error')
            continue
        estado.conf_vis   = values['-CONF-']
        estado.conf_audio = values['-CONF-AUDIO-']
        t_det.start()
        window['-DETENER-'].update(disabled=False)
        window['-PAUSA-'].update(disabled=False, text='⏸  Pausa')
        window['-INICIO-'].update(disabled=True)
        window['-ATRAS-'].update(disabled=True)
        window['-ADELANTE-'].update(disabled=True)
        window['-SEEK-'].update(disabled=True, value=0)
        window['-STATUS-'].update('Estado: Detectando  |  Cámara en vivo')

    # ── Cargar video ───────────────────────────────────────────────────────────
    elif event == '-VIDEO-':
        path = sg.popup_get_file(
            'Selecciona un video',
            file_types=(('Videos', '*.mp4 *.avi *.mov *.mkv'), ('Todos', '*.*')),
        )
        if not path:
            continue
        t_det = iniciar_captura(path, es_camara=False)
        if t_det is None:
            sg.popup_error('No se pudo abrir el video.', title='Error')
            continue
        estado.conf_vis   = values['-CONF-']
        estado.conf_audio = values['-CONF-AUDIO-']
        t_det.start()
        window['-DETENER-'].update(disabled=False)
        window['-PAUSA-'].update(disabled=False, text='⏸  Pausa')
        window['-INICIO-'].update(disabled=False)
        window['-ATRAS-'].update(disabled=False)
        window['-ADELANTE-'].update(disabled=False)
        window['-SEEK-'].update(disabled=False, value=0, range=(0, estado.total_frames))
        window['-STATUS-'].update(f'Estado: Reproduciendo  |  {os.path.basename(path)}')

    # ── Detener ────────────────────────────────────────────────────────────────
    elif event == '-REPETIR-':
        if estado.cap is not None:
            with estado.lock:
                estado.ultimas_boxes.clear()
                estado.log_detecciones.clear()
                estado.ultimo_frame = None   # fuerza al hilo nuevo a esperar frame fresco
                estado.frame_size   = None
            time.sleep(0.15)                 # deja que el hilo viejo termine su ciclo
            estado.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            estado._t_ultimo_frame = time.time()
            estado.corriendo = True
            t_det = threading.Thread(target=hilo_deteccion, daemon=True)
            t_det.start()
            window['-LOG-'].update('— sin detección —')
            window['-IMAGEN-'].update(data=PLACEHOLDER)
            window['-REPETIR-'].update(disabled=True, button_color=('white', '#555555'))
            window['-PAUSA-'].update(disabled=False, text='⏸  Pausa')
            window['-STATUS-'].update('Estado: Reproduciendo')

    elif event == '-DETENER-':
        window['-REPETIR-'].update(disabled=True, button_color=('white', '#555555'))
        detener_todo()
        window['-IMAGEN-'].update(data=PLACEHOLDER)
        window['-DETENER-'].update(disabled=True)
        window['-PAUSA-'].update(disabled=True, text='⏸  Pausa')
        window['-INICIO-'].update(disabled=True)
        window['-ATRAS-'].update(disabled=True)
        window['-ADELANTE-'].update(disabled=True)
        window['-SEEK-'].update(disabled=True, value=0)
        window['-LOG-'].update('— sin detección —')
        window['-FPS-'].update('')
        window['-STATUS-'].update('Estado: Detenido')

    # ── Pausa / Reanudar ───────────────────────────────────────────────────────
    elif event == '-PAUSA-':
        estado.pausado = not estado.pausado
        window['-PAUSA-'].update('▶  Reanudar' if estado.pausado else '⏸  Pausa')

    # ── Controles de video ─────────────────────────────────────────────────────
    elif event == '-INICIO-' and not estado.es_camara and estado.cap:
        estado.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        window['-SEEK-'].update(value=0)

    elif event == '-ATRAS-' and not estado.es_camara and estado.cap:
        pos = max(0, int(estado.cap.get(cv2.CAP_PROP_POS_FRAMES)) - int(estado.fps_video * 10))
        estado.cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        estado._t_ultimo_frame = time.time()
        window['-SEEK-'].update(value=pos)

    elif event == '-ADELANTE-' and not estado.es_camara and estado.cap:
        pos = min(estado.total_frames,
                  int(estado.cap.get(cv2.CAP_PROP_POS_FRAMES)) + int(estado.fps_video * 10))
        estado.cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        estado._t_ultimo_frame = time.time()
        window['-SEEK-'].update(value=pos)

    elif event == '-SEEK-' and not estado.es_camara and estado.cap:
        estado.cap.set(cv2.CAP_PROP_POS_FRAMES, int(values['-SEEK-']))
        estado._t_ultimo_frame = time.time()

    # ── Captura y display ──────────────────────────────────────────────────────
    if not estado.corriendo or estado.pausado or estado.cap is None:
        continue

    # Control de velocidad: esperar si vamos rápido, saltar si vamos lento
    if not estado.es_camara:
        ahora    = time.time()
        intervalo = 1.0 / estado.fps_video
        elapsed  = ahora - estado._t_ultimo_frame

        if elapsed < intervalo:
            continue  # muy pronto para el siguiente frame, esperar

        # saltar todos los frames acumulados (máx 8 para no congelar la UI)
        frames_a_saltar = min(int(elapsed / intervalo) - 1, 8)
        for _ in range(max(0, frames_a_saltar)):
            if not estado.cap.grab():
                break
        estado._t_ultimo_frame = ahora

    ret, frame = estado.cap.read()
    if not ret:
        if not estado.es_camara:
            window['-STATUS-'].update('Estado: Video finalizado')
            window['-REPETIR-'].update(disabled=False, button_color=('white', '#1d3557'))
            window['-PAUSA-'].update(disabled=True, text='⏸  Pausa')
            estado.corriendo = False
        continue

    h, w = frame.shape[:2]
    scale = min(DISPLAY_W / w, DISPLAY_H / h)
    if scale < 1:
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
    fh, fw = frame.shape[:2]

    with estado.lock:
        estado.ultimo_frame = frame.copy()
        estado.frame_size   = (fw, fh)
        boxes = list(estado.ultimas_boxes)
        log   = list(estado.log_detecciones)

    # Dibujar bounding boxes
    for clase, conf, x1, y1, x2, y2, prox in boxes:
        color = COLORES.get(clase, (255, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        etiqueta = f"{clase} {conf:.0%} | {prox.upper()}"
        (tw, th), _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, etiqueta, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

    # FPS counter
    fps_count += 1
    if time.time() - t_fps >= 1.0:
        fps_actual = fps_count
        fps_count  = 0
        t_fps      = time.time()

    # Actualizar widgets
    window['-IMAGEN-'].update(data=frame_a_bytes(frame))
    window['-LOG-'].update('\n'.join(log) if log else '— sin detección —')
    window['-FPS-'].update(f'FPS display: {fps_actual}')

    if not estado.es_camara and estado.total_frames > 0:
        pos = int(estado.cap.get(cv2.CAP_PROP_POS_FRAMES))
        window['-SEEK-'].update(value=pos)
        pct = pos / estado.total_frames * 100
        window['-STATUS-'].update(
            f'Frame {pos}/{estado.total_frames}  ({pct:.0f}%)  |  FPS: {fps_actual}  |  '
            f'Detecciones: {len(boxes)}'
        )
    else:
        window['-STATUS-'].update(
            f'Cámara en vivo  |  FPS: {fps_actual}  |  Detecciones: {len(boxes)}'
        )

# ── Limpieza ───────────────────────────────────────────────────────────────────
detener_todo()
window.close()
pygame.mixer.quit()
shutil.rmtree(tmp_dir, ignore_errors=True)
