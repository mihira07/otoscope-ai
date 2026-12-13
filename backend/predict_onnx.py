import onnxruntime as ort
import numpy as np
from PIL import Image
import sys

CLASSES = [
    "Acute Otitis Media",
    "Cerumen Impaction",
    "Chronic Otitis Media",
    "Myringosclerosis",
    "Normal"
]

session = ort.InferenceSession(
    "models/model_cnn.onnx",
    providers=["CPUExecutionProvider"]
)

def predict(image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((224, 224))

    image = np.array(image).astype(np.float32) / 255.0

    # ImageNet normalization
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    image = ((image - mean) / std).astype(np.float32)
    image = np.transpose(image, (2, 0, 1))
    image = np.expand_dims(image, axis=0)

    logits = session.run(
        ["logits"],
        {"input": image}
    )[0]

    probabilities = np.exp(logits - np.max(logits))
    probabilities /= probabilities.sum(axis=1, keepdims=True)

    index = int(np.argmax(probabilities))

    print("\nPrediction:", CLASSES[index])
    print("Model score:", round(float(probabilities[0][index]) * 100, 2), "%")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict_onnx.py <image_path>")
    else:
        predict(sys.argv[1])