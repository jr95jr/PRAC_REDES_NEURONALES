from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model
import numpy as np
import os
import base64
from io import BytesIO
from PIL import Image

app = Flask(__name__)

# --------------------------
# Cargar modelo entrenado
# --------------------------
modelo_path = os.path.join(os.path.dirname(__file__), "modelo_fashion_mnist.h5")
model = load_model(modelo_path)

# --------------------------
# Endpoint raíz
# --------------------------
@app.route("/")
def index():
    return "API Fashion MNIST funcionando!"

# --------------------------
#  Endpoint de predicción
# --------------------------
@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    if "input" not in data:
        return jsonify({"error": "Se requiere 'input'"}), 400

    # --------------------------
    #  Convertir input en array numpy
    # --------------------------
    try:
        input_array = np.array(data["input"])

        # Validar tamaño de imagen
        if input_array.shape != (28,28):
            return jsonify({"error": "La imagen debe tener tamaño 28x28"}), 400

        # Dar reshape para modelo CNN
        input_data = input_array.reshape(1,28,28,1).astype('float32')
        input_data /= 255.0  # Normalizar
    except Exception as e:
        return jsonify({"error": f"No se pudo procesar la imagen: {str(e)}"}), 400

    # --------------------------
    #  Realizar predicción
    # --------------------------
    prediction = model.predict(input_data)[0]
    predicted_class = int(np.argmax(prediction))
    probabilities = prediction.tolist()

    return jsonify({
        "prediction": predicted_class,
        "probabilities": probabilities
    })

# Ejecutar la app
# --------------------------
if __name__ == "__main__":
    # host="0.0.0.0" para poder desplegar en la nube
    app.run(host="0.0.0.0", port=5000, debug=False)
