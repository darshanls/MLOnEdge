"""
compare_results.py
Lab 1 — Step 5: Side-by-side edge vs cloud comparison.
The cloud server must be running (python cloud_server.py).
"""
import os
import sys
import json
import time
import numpy as np
import requests

try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        from tensorflow.lite.python.interpreter import Interpreter

URL = os.environ.get("CLOUD_INFER_URL", "http://127.0.0.1:8000/infer")
HEALTH_URL = os.environ.get("CLOUD_HEALTH_URL", "http://127.0.0.1:8000/")
N = 100


def main():
    x = (
        np.load("test_sample.npy")
        if os.path.exists("test_sample.npy")
        else np.random.rand(1, 28, 28, 1).astype(np.float32)
    )

    # ── Edge benchmark ─────────────────────────────────────────
    interp = Interpreter("model.tflite")
    interp.allocate_tensors()
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    interp.set_tensor(inp["index"], x)
    interp.invoke()  # warm-up

    edge_t = []
    for _ in range(N):
        t0 = time.perf_counter()
        interp.set_tensor(inp["index"], x)
        interp.invoke()
        edge_t.append((time.perf_counter() - t0) * 1000.0)
    e_pred = int(np.argmax(interp.get_tensor(out["index"])))
    e_conf = float(np.max(interp.get_tensor(out["index"])))

    # ── Cloud benchmark ────────────────────────────────────────
    payload = {"data": x.flatten().tolist()}
    payload_bytes = len(json.dumps(payload).encode("utf-8"))

    try:
        requests.get(HEALTH_URL, timeout=5).raise_for_status()
    except Exception as exc:
        print(f"ERROR: start cloud_server.py first ({exc})")
        sys.exit(1)

    requests.post(URL, json=payload, timeout=10).raise_for_status()  # warm-up

    cloud_t, server_t = [], []
    res_json = None
    for _ in range(N):
        t0 = time.perf_counter()
        res = requests.post(URL, json=payload, timeout=10)
        cloud_t.append((time.perf_counter() - t0) * 1000.0)
        res_json = res.json()
        server_t.append(res_json["server_latency_ms"])
    c_pred = int(res_json["prediction"])
    c_conf = float(res_json["confidence"])

    e, c, s = np.array(edge_t), np.array(cloud_t), np.array(server_t)
    speedup = c.mean() / e.mean()
    advantage_ms = c.mean() - e.mean()

    print("\n" + "=" * 65)
    print(f'  {"METRIC":<28} {"EDGE":>16} {"CLOUD RTT":>16}')
    print("=" * 65)
    print(f'  {"Mean latency (ms)":<28} {e.mean():>16.3f} {c.mean():>16.3f}')
    print(f'  {"Median (ms)":<28} {np.median(e):>16.3f} {np.median(c):>16.3f}')
    print(f'  {"p95 latency (ms)":<28} {np.percentile(e, 95):>16.3f} {np.percentile(c, 95):>16.3f}')
    print(f'  {"Throughput (inf/s)":<28} {1000.0 / e.mean():>16.0f} {1000.0 / c.mean():>16.0f}')
    print(f'  {"Data sent per call":<28} {"0 bytes":>16} {payload_bytes:>13,} B')
    print(f'  {"Network required":<28} {"No":>16} {"Yes":>16}')
    print(f'  {"Prediction":<28} {e_pred:>16} {c_pred:>16}')
    print("=" * 65)
    print(f"\n  Cloud server compute mean: {s.mean():.3f} ms")
    print(f"  Edge advantage (RTT-Edge): {advantage_ms:.3f} ms")
    print(f"  Edge speedup             : {speedup:.1f}x faster than cloud RTT")
    print(f"  Bandwidth per inference  : {payload_bytes:,} bytes  ({payload_bytes / 1024:.1f} KB)")
    print(
        f"  At 30 FPS bandwidth need : {payload_bytes * 30 / 1024:.0f} KB/s  "
        f"({payload_bytes * 30 / 1024 / 1024:.2f} MB/s)"
    )
    print(f"  Predictions match?       : {'Yes' if e_pred == c_pred else 'No'}")
    print("=" * 65)

    os.makedirs("results", exist_ok=True)
    summary = {
        "n_runs": N,
        "edge": {
            "mean_ms": float(e.mean()),
            "median_ms": float(np.median(e)),
            "p95_ms": float(np.percentile(e, 95)),
            "max_ms": float(e.max()),
            "throughput_inf_per_sec": float(1000.0 / e.mean()),
            "prediction": e_pred,
            "confidence": e_conf,
            "latencies_ms": [float(v) for v in e],
        },
        "cloud": {
            "server_mean_ms": float(s.mean()),
            "server_p95_ms": float(np.percentile(s, 95)),
            "rtt_mean_ms": float(c.mean()),
            "rtt_median_ms": float(np.median(c)),
            "rtt_p95_ms": float(np.percentile(c, 95)),
            "rtt_max_ms": float(c.max()),
            "throughput_inf_per_sec": float(1000.0 / c.mean()),
            "payload_bytes": int(payload_bytes),
            "prediction": c_pred,
            "confidence": c_conf,
            "latencies_ms": [float(v) for v in c],
            "server_latencies_ms": [float(v) for v in s],
        },
        "edge_advantage_ms": float(advantage_ms),
        "edge_speedup": float(speedup),
        "bandwidth_30fps_kbps": float(payload_bytes * 30 / 1024.0),
        "bandwidth_30fps_mbps": float(payload_bytes * 30 / 1024.0 / 1024.0),
        "predictions_match": bool(e_pred == c_pred),
    }
    with open("results/step5_compare.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
