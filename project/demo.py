import cv2
import numpy as np
import time
from config import IMAGE_SIZE, CHANNELS, BUFFER_SIZE
from model import load_model, predict_with_model
from config import IMAGE_SIZE, CHANNELS, BUFFER_SIZE, PREDICTION_INTERVAL

current_text = ""
last_letter = ""
predictions = []

last_prediction_time = 0

# Cargamos el modelo
rks, model = load_model()

def preprocess_frame(frame):
    # Convertimos el frame de la camara a escala de grises
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Aplicamos blur suave para reducir ruido
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    # Redimensionamos la imagen al tamaño q tiene que ser
    resized = cv2.resize(blurred, (IMAGE_SIZE, IMAGE_SIZE))
    # Normalizamos los pixeles para que esten entre 0 y 1
    normalized = resized.astype(np.float32) / 255.0
    # Agregamos el canal hacerle reshape a (64,64,1)
    image = normalized.reshape(IMAGE_SIZE, IMAGE_SIZE, CHANNELS)

    return image

def update_text(pred):
    global current_text, last_letter, predictions

    # Guardamos las ultimas predicciones para evitar ruido
    predictions.append(pred)

    if len(predictions) > BUFFER_SIZE:
        predictions.pop(0)

    # Solo agregamos la letra si se repite varias veces seguidas
    if predictions.count(pred) == BUFFER_SIZE and pred != last_letter:
        current_text += pred
        last_letter = pred

    return current_text

def main():
    global last_prediction_time
    global current_text
    global last_letter
    global predictions

    # Abrimos la camara
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("No se pudo abrir la camara")
        return

    while True:
        ret, frame = cap.read()

        if not ret:
            print("No se pudo leer el frame de la camara")
            break

        # Volteamos el frame completo
        frame = cv2.flip(frame, 1)
        # Mostramos el cuadrito verde para hacer la seña
        x1, y1, x2, y2 = 100, 100, 350, 350
        roi = frame[y1:y2, x1:x2]
        current_time = time.time()
        pred = ""

        # Solo hacemos una prediccion cada cierto tiempo para que el modelo no se vuelva loco
        if current_time - last_prediction_time >= PREDICTION_INTERVAL:
            image = preprocess_frame(roi)

            #pruebita
            cv2.imshow("Imagen que entra al modelo", image)

            # Hacemos la prediccion usando el modelo ya cargado
            pred = predict_with_model(image, rks, model)
            update_text(pred)
            last_prediction_time = current_time

        # Dibujamos la zona de captura osea el cuadrito verde
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Mostramos la letra detectada actualmente
        cv2.putText(frame, f"Prediccion: {pred}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Mostramos el texto construido
        cv2.putText(frame, f"Texto: {current_text}", (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.putText(frame, "Presiona Q para salir, C para borrar", (30, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("Reconocimiento de señas", frame)
        #Esperamos a que el usuario presione una tecla
        key = cv2.waitKey(1) & 0xFF
        #si preciona Q se cierra el programa
        if key == ord("q"):
            break
        #si presiona C se borra el texto en pantalla y las predicciones acumuladas
        if key == ord("c"):
            current_text = ""
            last_letter = ""
            predictions = []

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()