import requests
import numpy as np
from tensorflow.keras.datasets import fashion_mnist

# Cargar datos de prueba (Fashion MNIST)
(_, _), (x_test, y_test) = fashion_mnist.load_data()

# Elegir una imagen de prueba
index = 0  # puedes cambiar el índice para probar otras imágenes
image = x_test[index]

# Convertir a lista para enviar por JSON
input_data = image.tolist()

# URL de la API
url = "http://127.0.0.1:5000/predict"

# Crear payload
payload = {"input": input_data}

# Enviar POST request
response = requests.post(url, json=payload)

# Mostrar resultados
if response.status_code == 200:
    print("Predicción:", response.json()["prediction"])
    print("Etiqueta real:", y_test[index])
else:
    print("Error:", response.status_code, response.json())
