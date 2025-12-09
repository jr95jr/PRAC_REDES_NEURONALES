# API Fashion MNIST

Este proyecto es un backend en Flask que utiliza un modelo de red neuronal entrenado
sobre el dataset Fashion MNIST para predecir la clase de una imagen de ropa.

## Endpoints

- GET `/` : Verifica que la API esté funcionando.
- POST `/predict` : Recibe un JSON con la imagen flatten y devuelve la predicción.

### Ejemplo de uso

```bash
curl -X POST http://localhost:5000/predict \
-H "Content-Type: application/json" \
-d '{"input": [0.0, 0.1, 0.2, ..., 0.0]}'
