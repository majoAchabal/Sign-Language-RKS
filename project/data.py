import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split

IMAGE_SIZE = 64

# Mapeo fijo NO CAMBIAR
LABEL_MAP = {
    'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4,
    'F': 5, 'G': 6, 'H': 7, 'I': 8, 'J': 9,
    'K': 10, 'L': 11, 'M': 12, 'N': 13, 'O': 14,
    'P': 15, 'Q': 16, 'R': 17, 'S': 18, 'T': 19,
    'U': 20, 'V': 21, 'W': 22, 'X': 23, 'Y': 24,
    'Z': 25
}

# Cantidad de imagenes por letra probar subir a 2000 despues
MAX_IMAGES_PER_CLASS = 1000

def load_images_from_folder(folder_path):
    X = []
    y = []

    for label in os.listdir(folder_path):
        label_path = os.path.join(folder_path, label)

        if not os.path.isdir(label_path):
            continue

        if label not in LABEL_MAP:
            continue

        # Tomamos una cierta cantidad e imagenes por letra para que el entrenamiento no tarde tanto
        image_names = os.listdir(label_path)[:MAX_IMAGES_PER_CLASS]

        for img_name in image_names:
            img_path = os.path.join(label_path, img_name)
            # Leemos imagen
            img = cv2.imread(img_path)
            if img is None:
                continue

            # Convertimos a gris
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            # Redimensionamos a 64x64
            img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
            # Normalizamos los pixeles a 0-1
            img = img.astype(np.float32) / 255.0
            # Hacemos reshape a (64,64,1)
            img = np.reshape(img, (IMAGE_SIZE, IMAGE_SIZE, 1))
            X.append(img)
            y.append(LABEL_MAP[label])

    X = np.array(X, dtype=np.float32)
    y = np.array(y)

    return X, y

def load_data():
    # Ruta donde esta el dataset
    dataset_path = "dataset"

    X, y = load_images_from_folder(dataset_path)

    # Dividimos train/test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    return X_train, y_train, X_test, y_test