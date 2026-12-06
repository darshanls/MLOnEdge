"""
build_model.py
Lab 1 — Step 1: Train a compact MNIST CNN.
Represents the cloud training phase of the Edge AI lifecycle.
"""
import os
import json
import numpy as np
import tensorflow as tf


def dir_size_bytes(path: str) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            total += os.path.getsize(os.path.join(root, fname))
    return total


def main():
    # Set deterministic seeds for reproducible results
    tf.keras.utils.set_random_seed(42)

    # ── 1. Load and preprocess MNIST ──────────────────────────
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    x_train = x_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
    x_test = x_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0

    print(f"Training samples : {len(x_train):,}")
    print(f"Test samples     : {len(x_test):,}")

    # ── 2. Define model architecture ──────────────────────────
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(28, 28, 1)),
            tf.keras.layers.Conv2D(
                8, kernel_size=3, activation="relu", padding="same"
            ),
            tf.keras.layers.MaxPooling2D(pool_size=2),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(10, activation="softmax"),
        ],
        name="mnist_cnn",
    )

    model.summary()

    # ── 3. Compile ─────────────────────────────────────────────
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    # ── 4. Train ───────────────────────────────────────────────
    history = model.fit(
        x_train,
        y_train,
        epochs=5,
        batch_size=64,
        validation_split=0.1,
        verbose=1,
    )

    # ── 5. Evaluate ────────────────────────────────────────────
    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nTest accuracy : {acc:.4f}  ({acc * 100:.2f}%)")
    print(f"Test loss     : {loss:.4f}")

    # ── 6. Save Keras model and TensorFlow SavedModel ─────────
    model.save("mnist_model.keras")
    print("\n[OK] Keras model saved to mnist_model.keras")

    model.export("mnist_model")
    print("[OK] SavedModel exported to mnist_model/")

    # Save one test sample for consistent benchmarking later
    np.save("test_sample.npy", x_test[:1])
    print(f"[OK] Test sample saved to test_sample.npy (true label: {int(y_test[0])})")

    # Save metrics summary for downstream reporting
    os.makedirs("results", exist_ok=True)
    summary = {
        "train_samples": int(len(x_train)),
        "test_samples": int(len(x_test)),
        "total_params": int(model.count_params()),
        "test_loss": float(loss),
        "test_accuracy": float(acc),
        "test_sample_true_label": int(y_test[0]),
        "keras_size_kb": os.path.getsize("mnist_model.keras") / 1024.0,
        "savedmodel_size_kb": dir_size_bytes("mnist_model") / 1024.0,
        "history": {
            k: [float(v) for v in vals] for k, vals in history.history.items()
        },
    }
    with open("results/step1_build.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
