"""
ext_a_full_int8.py
Lab 1 — Extension A: Full Integer Quantization (INT8 weights + activations).
Compares model size, inference latency, and 1,000-image accuracy against
dynamic-range quantization (model.tflite).
"""
import os
import time
import json
import numpy as np
import tensorflow as tf

try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    from tensorflow.lite.python.interpreter import Interpreter


def benchmark_and_eval(model_path: str, x_test: np.ndarray, y_test: np.ndarray, n_latency: int = 100):
    interp = Interpreter(model_path=model_path)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]

    is_uint8 = inp["dtype"] == np.uint8
    in_scale, in_zp = inp["quantization"]

    def prepare_input(img_batch: np.ndarray) -> np.ndarray:
        if is_uint8:
            q = np.round(img_batch / in_scale + in_zp)
            return np.clip(q, 0, 255).astype(np.uint8)
        return img_batch.astype(np.float32)

    # Warm-up
    sample = prepare_input(x_test[:1])
    interp.set_tensor(inp["index"], sample)
    interp.invoke()

    # Latency benchmark on 1 sample
    times = []
    for _ in range(n_latency):
        t0 = time.perf_counter()
        interp.set_tensor(inp["index"], sample)
        interp.invoke()
        times.append((time.perf_counter() - t0) * 1000.0)
    times = np.array(times)

    # Evaluate across 1,000 test images
    eval_count = 1000
    correct = 0
    for i in range(eval_count):
        x_in = prepare_input(x_test[i : i + 1])
        interp.set_tensor(inp["index"], x_in)
        interp.invoke()
        pred = int(np.argmax(interp.get_tensor(out["index"])))
        if pred == int(y_test[i]):
            correct += 1

    return {
        "model_path": model_path,
        "input_dtype": str(inp["dtype"]),
        "output_dtype": str(out["dtype"]),
        "size_kb": os.path.getsize(model_path) / 1024.0,
        "mean_ms": float(times.mean()),
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "accuracy_1000": correct / eval_count,
        "correct_1000": correct,
    }


def main():
    model = tf.keras.models.load_model("mnist_model.keras")
    (x_train, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
    x_test = x_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0

    def representative_dataset():
        for img in x_train[:200]:
            yield [img[np.newaxis]]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.uint8
    converter.inference_output_type = tf.uint8

    tflite_int8 = converter.convert()
    with open("model_int8.tflite", "wb") as f:
        f.write(tflite_int8)
    print(f"[OK] Saved model_int8.tflite ({len(tflite_int8) / 1024.0:.2f} KB)")

    dyn_res = benchmark_and_eval("model.tflite", x_test, y_test)
    int8_res = benchmark_and_eval("model_int8.tflite", x_test, y_test)

    print("\n" + "=" * 68)
    print("  EXTENSION A: DYNAMIC-RANGE vs FULL INT8 QUANTIZATION")
    print("=" * 68)
    print(f'  {"Metric":<28} {"Dynamic-Range":>18} {"Full INT8":>18}')
    print("-" * 68)
    print(f'  {"Input/Output dtype":<28} {"float32":>18} {"uint8":>18}')
    print(f'  {"Model size (KB)":<28} {dyn_res["size_kb"]:>18.2f} {int8_res["size_kb"]:>18.2f}')
    print(f'  {"Mean latency (ms)":<28} {dyn_res["mean_ms"]:>18.3f} {int8_res["mean_ms"]:>18.3f}')
    print(f'  {"p95 latency (ms)":<28} {dyn_res["p95_ms"]:>18.3f} {int8_res["p95_ms"]:>18.3f}')
    print(
        f'  {"Accuracy (1,000 imgs)":<28} '
        f'{dyn_res["accuracy_1000"] * 100:>17.2f}% '
        f'{int8_res["accuracy_1000"] * 100:>17.2f}%'
    )
    print("=" * 68)

    os.makedirs("results", exist_ok=True)
    with open("results/ext_a_full_int8.json", "w", encoding="utf-8") as f:
        json.dump({"dynamic_range": dyn_res, "full_int8": int8_res}, f, indent=2)


if __name__ == "__main__":
    main()
