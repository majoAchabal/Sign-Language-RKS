from data import load_data
from model import train, load_model
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
import matplotlib.pyplot as plt
import numpy as np

X_train, y_train, X_test, y_test = load_data()

# Guardamos una copia de las clases antes de aplanar las imagenes
y_train_original = y_train.copy()

# El modelo espera las imagenes aplanadas para entrenar
X_train = X_train.reshape(len(X_train), -1)
X_test = X_test.reshape(len(X_test), -1)

# Entrenamos y guardamos el modelo
train(X_train, y_train)

print("Modelo entrenado y guardado como sign_model.pkl")

# Cargamos el modelo entrenado para probarlo con los datos de train y test
rks, model = load_model()
# Transformamos los datos usando el mismo RKS del entrenamiento
X_train_rks = rks.transform(X_train)
X_test_rks = rks.transform(X_test)
# Hacemos predicciones con el modelo entrenado
y_train_pred = model.predict(X_train_rks)
y_test_pred = model.predict(X_test_rks)
# Calculamos el accuracy para ver si el modelo aprendio bien
train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)

print("Accuracy en train:", train_accuracy)
print("Accuracy en test:", test_accuracy)

# Comparamos train y test para revisar si hay overfitting o underfitting
diferencia = train_accuracy - test_accuracy
print("Diferencia entre train y test:", diferencia)

if train_accuracy < 0.70 and test_accuracy < 0.70:
    print("Posible underfitting: el modelo no esta aprendiendo lo suficiente")
elif diferencia > 0.15:
    print("Posible overfitting: el modelo aprende bien en train pero baja mucho en test")
else:
    print("Todo bien, no se observa overfitting ni underfitting fuerte")


# Mostramos un reporte de clasificacion por cada letra
print("Reporte de clasificacion:")
print(classification_report(y_test, y_test_pred))

# Letras del alfabeto para los graficos
letters = [chr(i + 65) for i in range(26)]

# Matriz de confusion para ver en que letras se equivoca mas
cm = confusion_matrix(y_test, y_test_pred)

plt.figure(figsize=(12, 10))
plt.imshow(cm)
plt.title("Matriz de confusion")
plt.xlabel("Prediccion")
plt.ylabel("Valor real")
plt.xticks(range(26), letters)
plt.yticks(range(26), letters)
plt.colorbar()
plt.tight_layout()
plt.savefig("matriz_confusion.png")

# Calculamos precision, recall y f1-score por cada letra
precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_test_pred, zero_division=0)

plt.figure(figsize=(14, 6))
plt.plot(letters, precision, marker="o", label="Precision")
plt.plot(letters, recall, marker="o", label="Recall")
plt.plot(letters, f1, marker="o", label="F1-score")
plt.title("Metricas por letra")
plt.xlabel("Letra")
plt.ylabel("Score")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig("metricas_por_letra.png")

# Grafico EDA para ver cuantas imagenes hay por letra en train
unique, counts = np.unique(y_train_original, return_counts=True)

plt.figure(figsize=(12, 5))
plt.bar([letters[i] for i in unique], counts)
plt.title("Cantidad de imagenes por letra en train")
plt.xlabel("Letra")
plt.ylabel("Cantidad de imagenes")
plt.tight_layout()
plt.savefig("cantidad_imagenes_por_letra.png")