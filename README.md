# Sistema de Detección de Señales de Tránsito

Sistema de visión por computadora que detecta señales de tránsito en tiempo real usando YOLOv8 y emite alertas de voz según la proximidad de la señal.

## Señales detectadas

| Señal | Alerta de voz |
|---|---|
| Ceda el paso | "Ceda el paso, [proximidad]" |
| Disco pare | "Disco pare, [proximidad]" |
| Lomo de toro | "Lomo de toro, [proximidad]" |
| No virar derecha | "No virar derecha, [proximidad]" |
| No virar izquierda | "No virar izquierda, [proximidad]" |
| Paso peatonal | "Paso peatonal, [proximidad]" |
| Prohibido estacionar | "Prohibido estacionar, [proximidad]" |

La proximidad se estima como: **lejana** / **próxima** / **cercana** según el tamaño del bounding box en el frame.

## Requisitos

- Python 3.10+
- Cámara web (para detección en tiempo real)
- Conexión a internet (solo la primera vez, para generar los audios con gTTS)

## Instalación

```bash
git clone https://github.com/tu-usuario/tu-repo.git
cd tu-repo
pip install -r requirements.txt
```

## Uso

### Opción 1 — Interfaz gráfica (recomendado)

```bash
python gui.py
```

O en Windows, hacer doble clic en `Iniciar_Sistema.bat`.

### Opción 2 — Línea de comandos

```bash
# Cámara en tiempo real
python tiempo_real.py

# Archivo de video
python tiempo_real.py video.mp4

# Carpeta de fotos
python tiempo_real.py carpeta/
```

## Modelo

El modelo `mejor_modelo.pt` está incluido en el repositorio (21 MB, entrenado con YOLOv8s).

**Métricas en el conjunto de prueba:**

| Métrica | Valor |
|---|---|
| mAP50 | 0.978 |
| mAP50-95 | 0.746 |
| Precisión | 0.884 |
| Recall | 0.949 |

## Tecnologías

- [YOLOv8](https://github.com/ultralytics/ultralytics) — detección de objetos
- [OpenCV](https://opencv.org/) — captura y procesamiento de video
- [gTTS](https://gtts.readthedocs.io/) — síntesis de voz
- [pygame](https://www.pygame.org/) — reproducción de audio
- [PySimpleGUI](https://www.pysimplegui.com/) — interfaz gráfica
