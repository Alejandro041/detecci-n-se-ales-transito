from roboflow import Roboflow
from ultralytics import YOLO
from dotenv import load_dotenv
import os
import shutil

load_dotenv()

#  CONFIGURACION — la API key va en el archivo .env
API_KEY    = os.getenv("ROBOFLOW_API_KEY")
WORKSPACE  = "alejandro-gonzalez-ddi3o"
PROJECT    = "my-first-project-71mut"
VERSION    = 3  # dataset actualizado con fotos nuevas

#  PARAMETROS DE ENTRENAMIEN
MODELO     = "yolov8s.pt"   
EPOCHS     = 100
IMG_SIZE   = 640
BATCH      = 8              
PROYECTO_NOMBRE = "señales_transito_v3"

def main():
    print("\n=== DESCARGANDO DATASET DESDE ROBOFLOW ===")
    rf = Roboflow(api_key=API_KEY)
    proyecto = rf.workspace(WORKSPACE).project(PROJECT)
    dataset = proyecto.version(VERSION).download("yolov8")
    

    print("\n=== INICIANDO ENTRENAMIENTO ===")
    modelo = YOLO(MODELO)
    resultados = modelo.train(
        data=os.path.join(dataset.location, "data.yaml"),
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH,
        name=PROYECTO_NOMBRE,
        device=0,           # 0 = GPU, 'cpu' = CPU
        patience=20,        # detiene si no mejora en 20 epochs
        workers=0,          # necesario en Windows para evitar error de memoria compartida
        save=True,
        plots=True,
    )

    # Ruta del mejor modelo entrenado
    mejor_modelo = os.path.join("runs", "detect", PROYECTO_NOMBRE, "weights", "best.pt")

    print("\n=== EXPORTANDO MODELO ===")
    modelo_final = YOLO(mejor_modelo)

    # Exportar a ONNX (compatible con cualquier plataforma)
    modelo_final.export(format="onnx")

    # Copiar best.pt a la carpeta del dataset para tenerlo a mano
    destino = os.path.join(os.path.dirname(__file__), "mejor_modelo.pt")
    shutil.copy(mejor_modelo, destino)

    print(f"\n✓ Entrenamiento completo")
    print(f"✓ Mejor modelo guardado en: {destino}")
    print(f"✓ Resultados completos en: runs/detect/{PROYECTO_NOMBRE}/")
    print(f"\nMetricas finales:")
    print(f"  mAP50:    {resultados.results_dict.get('metrics/mAP50(B)', 'N/A'):.4f}")
    print(f"  mAP50-95: {resultados.results_dict.get('metrics/mAP50-95(B)', 'N/A'):.4f}")

if __name__ == "__main__":
    main()
