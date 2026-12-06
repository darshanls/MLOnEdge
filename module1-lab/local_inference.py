"""
local_inference.py
Lab 1 — Step 3: Edge inference benchmark using TFLite.
"""
import os
import time
import json
import numpy as np

try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        from tensorflow.lite.python.interpreter import Interpreter


def main():
    # ── 1. Load model ──────────────────────────────────────────
    interpreter = Interpreter(model_path="model.tflite")
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    print(f"Input shape  : {inp['shape']}")
    print(f"Output shape : {out['shape']}")

    # ── 2. Load test sample ────────────────────────────────────
    x = (
        np.load("test_sample.npy")
        if os.path.exists("test_sample.npy")
        else np.random.rand(1, 28, 28, 1).astype(np.float32)
    )

    # ── 3. Warm-up (JIT / kernel init, not measured) ───────────
    interpreter.set_tensor(inp["index"], x)
    interpreter.invoke()

    # ── 4. Benchmark: 100 inferences ───────────────────────────
    n_runs = 100
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        interpreter.set_tensor(inp["index"], x)
        interpreter.invoke()
        times.append((time.perf_counter() - t0) * 1000.0)

    times = np.array(times)
    output_probs = interpreter.get_tensor(out["index"])
    pred = int(np.argmax(output_probs))
    conf = float(np.max(output_probs))

    # ── 5. Report ──────────────────────────────────────────────
    print("\n" + "=" * 50)
    print("  EDGE INFERENCE RESULTS")
    print("=" * 50)
    print(f"  Predicted class  : {pred}")
    print(f"  Confidence       : {conf:.4f}")
    print(f"  Mean latency     : {times.mean():.3f} ms")
    print(f"  Median latency   : {np.median(times):.3f} ms")
    print(f"  p95 latency      : {np.percentile(times, 95):.3f} ms")
    print(f"  Max latency      : {times.max():.3f} ms")
    print(f"  Throughput       : {1000.0 / times.mean():.0f} inferences/sec")
    print("=" * 50)
    print("  RECORD THESE VALUES IN YOUR RESULTS TABLE")

    os.makedirs("results", exist_ok=True)
    summary = {
        "n_runs": n_runs,
        "prediction": pred,
        "confidence": conf,
        "mean_ms": float(times.mean()),
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "max_ms": float(times.max()),
        "min_ms": float(times.min()),
        "throughput_inf_per_sec": float(1000.0 / times.mean()),
        "latencies_ms": [float(v) for v in times],
    }
    with open("results/step3_edge.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
