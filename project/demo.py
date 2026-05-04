import cv2
import numpy as np
import time

from config import IMAGE_SIZE, CHANNELS, BUFFER_SIZE
from model import predict


current_text = ""
last_letter = ""
predictions = []

PREDICTION_INTERVAL = 0.3
last_prediction_time = 0


def preprocess_frame(frame):
    # Convertimos el frame de la camara a escala de grises
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Redimensionamos la imagen al tamaño que acordamos en el contrato
    resized = cv2.resize(gray, (IMAGE_SIZE, IMAGE_SIZE))

    # Normalizamos los pixeles para que esten entre 0 y 1
    normalized = resized.astype(np.float32) / 255.0

    # Agregamos el canal para que quede con shape (64, 64, 1)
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
    global last_prediction_time, current_text, last_letter, predictions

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

        # Mostramos un recuadro para que la seña se haga en esa zona
        x1, y1, x2, y2 = 100, 100, 350, 350
        roi = frame[y1:y2, x1:x2]

        current_time = time.time()

        if current_time - last_prediction_time >= PREDICTION_INTERVAL:
            image = preprocess_frame(roi)
            pred = predict(image)
            update_text(pred)
            last_prediction_time = current_time

        # Dibujamos la zona de captura
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Mostramos el texto actual
        cv2.putText(frame, f"Texto: {current_text}", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.putText(frame, "Presiona Q para salir, C para borrar", (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Reconocimiento de señas", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == ord("c"):
            current_text = ""
            last_letter = ""
            predictions = []

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()