from ultralytics import YOLO
import os

MODELO   = r'c:/Users/penah/OneDrive/Escritorio/DATASET/mejor_modelo.pt'
CARPETA  = r'c:/Users/penah/OneDrive/Escritorio/DATASET/prueba'
SALIDA   = r'c:/Users/penah/OneDrive/Escritorio/DATASET/resultados_prueba'
CONFIANZA = 0.40

modelo = YOLO(MODELO)

imagenes = [os.path.join(CARPETA, f) for f in os.listdir(CARPETA)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))]

print(f"Probando modelo con {len(imagenes)} imágenes...\n")

resultados = modelo.predict(
    source=imagenes,
    conf=CONFIANZA,
    save=True,
    save_txt=False,
    project=os.path.dirname(SALIDA),
    name=os.path.basename(SALIDA),
    exist_ok=True,
)

# Resumen
detecciones = {}
sin_deteccion = []

for r in resultados:
    nombre = os.path.basename(r.path)
    if len(r.boxes) == 0:
        sin_deteccion.append(nombre)
    else:
        for box in r.boxes:
            clase = modelo.names[int(box.cls)]
            conf  = float(box.conf)
            detecciones.setdefault(clase, []).append(conf)

print("=" * 50)
print("  RESUMEN DE DETECCIONES")
print("=" * 50)
for clase, confs in sorted(detecciones.items()):
    promedio = sum(confs) / len(confs)
    print(f"  {clase:<25} {len(confs):>3} detecciones  (confianza prom: {promedio:.2f})")

print(f"\n  Sin detección: {len(sin_deteccion)} imágenes")
if sin_deteccion:
    for f in sin_deteccion:
        print(f"    - {f}")

print(f"\nImágenes con resultados guardadas en:")
print(f"  {SALIDA}")
