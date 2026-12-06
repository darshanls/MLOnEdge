"""
ext_c_fp32_vs_int8.py
Lab 1 — Extension C: Compare FP32 baseline vs Dynamic-Range INT8 (and Full INT8)
across the full 10,000-image MNIST test set: accuracy, latency, and file size.
Generates a 3-panel comparison bar chart at results/ext_c_fp32_vs_int8.png.
"""
import os
import time
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    from tensorflow.lite.python.interpreter import Interpreter


def evaluate_tflite(model_path: str, x_test: np.ndarray, y_test: np.ndarray, n_latency: int = 200):
    interp = Interpreter(model_path=model_path)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]

    is_uint8 = inp["dtype"] == np.uint8
    scale, zp = inp["quantization"]

    def prep(arr: np.ndarray) -> np.ndarray:
        if is_uint8:
            return np.clip(np.round(arr / scale + zp), 0, 255).astype(np.uint8)
        return arr.astype(np.float32)

    sample = prep(x_test[:1])
    interp.set_tensor(inp["index"], sample)
    interp.invoke()

    latencies = []
    for _ in range(n_latency):
        t0 = time.perf_counter()
        interp.set_tensor(inp["index"], sample)
        interp.invoke()
        latencies.append((time.perf_counter() - t0) * 1000.0)
    lat = np.array(latencies)

    correct = 0
    total = len(x_test)
    for i in range(total):
        interp.set_tensor(inp["index"], prep(x_test[i : i + 1]))
        interp.invoke()
        pred = int(np.argmax(interp.get_tensor(out["index"])))
        if pred == int(y_test[i]):
            correct += 1

    return {
        "model_path": model_path,
        "size_kb": os.path.getsize(model_path) / 1024.0,
        "mean_ms": float(lat.mean()),
        "p95_ms": float(np.percentile(lat, 95)),
        "accuracy_pct": (correct / total) * 100.0,
        "correct": correct,
        "total": total,
    }


def main():
    model = tf.keras.models.load_model("mnist_model.keras")
    (_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_test = x_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0

    # 1) FP32 baseline (no optimization)
    conv_fp32 = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_fp32 = conv_fp32.convert()
    with open("model_fp32.tflite", "wb") as f:
        f.write(tflite_fp32)

    # 2) Dynamic-range quantized (ensure model.tflite exists)
    if not os.path.exists("model.tflite"):
        conv_dyn = tf.lite.TFLiteConverter.from_keras_model(model)
        conv_dyn.optimizations = [tf.lite.Optimize.DEFAULT]
        with open("model.tflite", "wb") as f:
            f.write(conv_dyn.convert())

    fp32_res = evaluate_tflite("model_fp32.tflite", x_test, y_test)
    fp32_res["label"] = "FP32 Baseline"

    dyn_res = evaluate_tflite("model.tflite", x_test, y_test)
    dyn_res["label"] = "Dynamic INT8"

    variants = [fp32_res, dyn_res]
    if os.path.exists("model_int8.tflite"):
        full_res = evaluate_tflite("model_int8.tflite", x_test, y_test)
        full_res["label"] = "Full INT8"
        variants.append(full_res)

    print("\n" + "=" * 72)
    print("  EXTENSION C: FULL 10,000-IMAGE MNIST EVALUATION (FP32 vs INT8)")
    print("=" * 72)
    print(f'  {"Variant":<18} {"Size (KB)":>12} {"Mean Lat (ms)":>16} {"Top-1 Acc (%)":>16}')
    print("-" * 72)
    for v in variants:
        print(
            f'  {v["label"]:<18} {v["size_kb"]:>12.2f} {v["mean_ms"]:>16.3f} '
            f'{v["accuracy_pct"]:>15.2f}%'
        )
    print("=" * 72)

    # Generate comparison bar chart
    os.makedirs("results", exist_ok=True)
    labels = [v["label"] for v in variants]
    accs = [v["accuracy_pct"] for v in variants]
    lats = [v["mean_ms"] for v in variants]
    sizes = [v["size_kb"] for v in variants]
    colors = ["#2563eb", "#059669", "#d97706"][: len(variants)]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    fig.suptitle("Extension C: TFLite FP32 vs INT8 Quantization (10,000 Test Images)", fontsize=13, fontweight="bold")

    panels = [
        (axes[0], accs, "Top-1 Accuracy (%)", (max(90, min(accs) - 2), 100.2), "{:.2f}%"),
        (axes[1], lats, "Mean Latency (ms)", (0, max(lats) * 1.25), "{:.3f} ms"),
        (axes[2], sizes, "Model File Size (KB)", (0, max(sizes) * 1.2), "{:.1f} KB"),
    ]
    for ax, vals, title, ylim, fmt in panels:
        bars = ax.bar(labels, vals, color=colors, width=0.55, edgecolor="#1e293b", linewidth=0.7)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylim(*ylim)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.tick_params(axis="x", labelsize=9)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + (ylim[1] - ylim[0]) * 0.02,
                fmt.format(val),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig("results/ext_c_fp32_vs_int8.png", dpi=180)
    plt.close(fig)

    with open("results/ext_c_fp32_vs_int8.json", "w", encoding="utf-8") as f:
        json.dump(variants, f, indent=2)


if __name__ == "__main__":
    main()
