import hashlib
import json
import shutil
import sys

import joblib
import numpy as np
import tensorflow as tf

from pathlib import Path

# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

PKL_PATH = ROOT / "features" / "segment_head.pkl"
X_PATH = ROOT / "features" / "X.npy"
LABEL_PATH = ROOT / "features" / "label_map.json"
META_PATH = ROOT / "features" / "model_meta.json"

OUT_DIR = ROOT / "flutter_app" / "assets" / "models"
TFLITE_PATH = OUT_DIR / "segment_head.tflite"

TOLERANCE = 1e-5
VALIDATION_SAMPLES = 512

# --------------------------------------------------
# ENVIRONMENT
# --------------------------------------------------

print("=" * 65)
print("BIRDEAR — SEGMENT HEAD TFLITE EXPORT")
print("=" * 65)

print("TensorFlow:", tf.__version__)

for path in [PKL_PATH, X_PATH, LABEL_PATH, META_PATH]:
    if not path.exists():
        sys.exit(f"ERROR: Required file missing: {path}")

# --------------------------------------------------
# LOAD ORIGINAL MODEL
# --------------------------------------------------

print("\n[1/6] Loading Scikit-Learn model...")

mlp = joblib.load(PKL_PATH)

assert mlp.n_features_in_ == 1024
assert mlp.n_outputs_ == 66
assert mlp.hidden_layer_sizes == (512,)
assert mlp.activation == "relu"
assert mlp.out_activation_ == "logistic"
assert len(mlp.coefs_) == 2

w1, w2 = mlp.coefs_
b1, b2 = mlp.intercepts_

assert w1.shape == (1024, 512)
assert w2.shape == (512, 66)
assert b1.shape == (512,)
assert b2.shape == (66,)

print("Architecture verified: 1024 -> 512 -> 66")
print("Activation: ReLU -> Sigmoid")

# --------------------------------------------------
# VERIFY LABEL INTEGRITY
# --------------------------------------------------

print("\n[2/6] Verifying label metadata...")

label_bytes = LABEL_PATH.read_bytes()
label_hash = hashlib.sha256(label_bytes).hexdigest()

metadata = json.loads(META_PATH.read_text())

expected_hash = metadata["segment"]["label_map_sha256"]

if label_hash != expected_hash:
    sys.exit("ERROR: label_map.json SHA-256 mismatch!")

assert metadata["num_classes"] == 66
assert len(metadata["classes"]) == 66
assert len(mlp.classes_) == 66

print("Label mapping SHA-256 verified.")
print("Regional species classes:", len(metadata["classes"]))

# --------------------------------------------------
# BUILD EQUIVALENT KERAS MODEL
# --------------------------------------------------

print("\n[3/6] Reconstructing Keras model...")

model = tf.keras.Sequential([
    tf.keras.Input(shape=(1024,), name="birdnet_embedding"),
    tf.keras.layers.Dense(
        512,
        activation="relu",
        name="hidden_dense"
    ),
    tf.keras.layers.Dense(
        66,
        activation="sigmoid",
        name="species_probabilities"
    )
])

model.get_layer("hidden_dense").set_weights([w1, b1])
model.get_layer("species_probabilities").set_weights([w2, b2])

print("Original weights transferred successfully.")

# --------------------------------------------------
# LOAD REAL TRAINING EMBEDDINGS
# --------------------------------------------------

print("\n[4/6] Testing Keras numerical parity...")

X = np.load(X_PATH, mmap_mode="r")

assert X.ndim == 2
assert X.shape[1] == 1024
assert X.dtype == np.float32

# Select deterministic samples across the dataset.
indices = np.linspace(
    0,
    len(X) - 1,
    min(VALIDATION_SAMPLES, len(X)),
    dtype=int
)

X_test = np.asarray(X[indices], dtype=np.float32)

sklearn_output = mlp.predict_proba(X_test)

keras_output = model(
    X_test,
    training=False
).numpy()

keras_error = np.max(
    np.abs(sklearn_output - keras_output)
)

print(f"Samples tested: {len(X_test)}")
print(f"Scikit-Learn shape: {sklearn_output.shape}")
print(f"Keras shape: {keras_output.shape}")
print(f"Maximum absolute error: {keras_error:.10e}")

if keras_error >= TOLERANCE:
    sys.exit("ERROR: Keras parity validation failed!")

print("Keras parity PASSED.")

# --------------------------------------------------
# CONVERT TO FLOAT32 TFLITE
# --------------------------------------------------

print("\n[5/6] Converting to TensorFlow Lite...")

converter = tf.lite.TFLiteConverter.from_keras_model(model)

# Deliberately no quantization in initial export.
converter.optimizations = []

tflite_bytes = converter.convert()

print("TFLite model generated.")
print(f"Model size: {len(tflite_bytes) / 1024:.2f} KB")

# --------------------------------------------------
# VALIDATE ACTUAL TFLITE INTERPRETER
# --------------------------------------------------

print("\n[6/6] Validating TFLite inference...")

interpreter = tf.lite.Interpreter(
    model_content=tflite_bytes,
    num_threads=2
)

interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("Input tensor:", input_details[0]["shape"])
print("Input dtype:", input_details[0]["dtype"])
print("Output tensor:", output_details[0]["shape"])
print("Output dtype:", output_details[0]["dtype"])

assert tuple(input_details[0]["shape"]) == (1, 1024)
assert tuple(output_details[0]["shape"]) == (1, 66)
assert input_details[0]["dtype"] == np.float32
assert output_details[0]["dtype"] == np.float32

tflite_output = []

for sample in X_test:
    sample = sample.reshape(1, 1024)

    interpreter.set_tensor(
        input_details[0]["index"],
        sample
    )

    interpreter.invoke()

    result = interpreter.get_tensor(
        output_details[0]["index"]
    )

    tflite_output.append(result[0])

tflite_output = np.asarray(tflite_output)

tflite_error = np.max(
    np.abs(sklearn_output - tflite_output)
)

print(f"TFLite maximum absolute error: {tflite_error:.10e}")

if tflite_error >= TOLERANCE:
    sys.exit("ERROR: TFLite parity validation failed!")

print("TFLite parity PASSED.")

# --------------------------------------------------
# SAVE VERIFIED ARTIFACTS
# --------------------------------------------------

OUT_DIR.mkdir(parents=True, exist_ok=True)

TFLITE_PATH.write_bytes(tflite_bytes)

shutil.copy2(
    LABEL_PATH,
    OUT_DIR / "label_map.json"
)

shutil.copy2(
    META_PATH,
    OUT_DIR / "model_meta.json"
)

print("\n" + "=" * 65)
print("EXPORT SUCCESSFUL")
print("=" * 65)

print("Model:", TFLITE_PATH)
print(f"Size: {TFLITE_PATH.stat().st_size / 1024:.2f} KB")
print(f"Keras error: {keras_error:.10e}")
print(f"TFLite error: {tflite_error:.10e}")
print("Labels and metadata copied.")
print("=" * 65)
