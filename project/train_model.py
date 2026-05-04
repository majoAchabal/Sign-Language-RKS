from data import load_data
from model import train

X_train, y_train, X_test, y_test = load_data()

# el modelo espera las imagenes aplanadas para entrenar
X_train = X_train.reshape(len(X_train), -1)

train(X_train, y_train)

print("Modelo entrenado y guardado como sign_model.pkl")