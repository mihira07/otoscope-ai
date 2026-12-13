import onnxruntime as ort

model_path = "models/model_cnn.onnx"

session = ort.InferenceSession(
    model_path,
    providers=["CPUExecutionProvider"]
)

print("ONNX MODEL LOADED SUCCESSFULLY")

print("Input:", session.get_inputs()[0].name)
print("Input shape:", session.get_inputs()[0].shape)

print("Output:", session.get_outputs()[0].name)
print("Output shape:", session.get_outputs()[0].shape)