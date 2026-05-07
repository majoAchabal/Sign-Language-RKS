from data import load_data
from model import train, load_model
from sklearn.metrics import accuracy_score, classification_report

X_train, y_train, X_test, y_test = load_data()

# El modelo espera las imagenes aplanadas para entrenar
X_train = X_train.reshape(len(X_train), -1)
X_test = X_test.reshape(len(X_test), -1)

# Entrenamos y guardamos el modelo
train(X_train, y_train)

print("Modelo entrenado y guardado como sign_model.pkl")

# Cargamos el modelo entrenado para probarlo con los datos de test
rks, model = load_model()
# Transformamos los datos de test usando el mismo RKS del entrenamiento
X_test_rks = rks.transform(X_test)
# Hacemos predicciones con el modelo entrenado
y_pred = model.predict(X_test_rks)
# Calculamos el accuracy para saber que tan bien esta clasificando
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy en test:", accuracy)

# Mostramos un reporte de clasificacion por cada letra
print("Reporte de clasificacion:")
print(classification_report(y_test, y_pred))