"""
convert_to_tflite.py
Lab 1 — Step 2: Convert trained model to TFLite with dynamic-range quantization.
"""
import os
import json
import tensorflow as tf


def dir_size_bytes(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            total += os.path.getsize(os.path.join(root, fname))
    return total


def main():
    # Load the saved Keras model
    model = tf.keras.models.load_model("mnist_model.keras")
    print("Loaded model from mnist_model.keras")

    # Create converter
    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    # Enable dynamic-range quantization:
    #   - Weights: FP32 -> INT8 (~4x size reduction)
    #   - Activations: remain FP32 (no representative dataset needed)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    # Run conversion
    tflite_model = converter.convert()

    # Save the FlatBuffer
    with open("model.tflite", "wb") as f:
        f.write(tflite_model)

    # Report compression
    keras_size = os.path.getsize("mnist_model.keras") / 1024.0
    tfl_size = os.path.getsize("model.tflite") / 1024.0
    sm_size = dir_size_bytes("mnist_model") / 1024.0 if os.path.isdir("mnist_model") else None

    print("\n[OK] Conversion complete!")
    print(f"   Keras file size  : {keras_size:,.1f} KB")
    if sm_size is not None:
        print(f"   SavedModel size  : {sm_size:,.1f} KB")
    print(f"   TFLite size      : {tfl_size:,.1f} KB")
    print(f"   Compression (vs .keras)     : {keras_size / tfl_size:.2f}x")
    if sm_size is not None:
        print(f"   Compression (vs SavedModel) : {sm_size / tfl_size:.2f}x")

    os.makedirs("results", exist_ok=True)
    summary = {
        "keras_size_kb": keras_size,
        "savedmodel_size_kb": sm_size,
        "tflite_size_kb": tfl_size,
        "compression_vs_keras": keras_size / tfl_size,
        "compression_vs_savedmodel": (sm_size / tfl_size) if sm_size else None,
    }
    with open("results/step2_convert.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
