"""
ext_d_resilience_fallback.py
Lab 1 — Extension D: Connectivity Failure Simulation.
Implements retry-with-local-fallback: tries the cloud endpoint with a short
timeout and bounded retries, and gracefully falls back to local TFLite
inference when the cloud is unreachable.
"""
import os
import time
import json
import numpy as np
import requests

try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    from tensorflow.lite.python.interpreter import Interpreter


class ResilientEdgeCloudClient:
    def __init__(self, cloud_url: str, model_path: str = "model.tflite", timeout_s: float = 0.5, max_retries: int = 2):
        self.cloud_url = cloud_url
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.interpreter = Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        self.inp = self.interpreter.get_input_details()[0]
        self.out = self.interpreter.get_output_details()[0]

    def _local_infer(self, x: np.ndarray):
        t0 = time.perf_counter()
        self.interpreter.set_tensor(self.inp["index"], x)
        self.interpreter.invoke()
        ms = (time.perf_counter() - t0) * 1000.0
        probs = self.interpreter.get_tensor(self.out["index"])
        return int(np.argmax(probs)), float(np.max(probs)), ms

    def predict(self, x: np.ndarray) -> dict:
        payload = {"data": x.flatten().tolist()}
        t_total = time.perf_counter()
        attempts = 0
        last_error = None

        for attempt in range(1, self.max_retries + 1):
            attempts = attempt
            try:
                resp = requests.post(self.cloud_url, json=payload, timeout=self.timeout_s)
                resp.raise_for_status()
                body = resp.json()
                total_ms = (time.perf_counter() - t_total) * 1000.0
                return {
                    "mode": "cloud",
                    "attempts": attempts,
                    "prediction": int(body["prediction"]),
                    "confidence": float(body["confidence"]),
                    "total_latency_ms": round(total_ms, 3),
                    "error": None,
                }
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"

        # Graceful degradation: fall back to on-device TFLite inference
        pred, conf, local_ms = self._local_infer(x)
        total_ms = (time.perf_counter() - t_total) * 1000.0
        return {
            "mode": "local_fallback",
            "attempts": attempts,
            "prediction": pred,
            "confidence": round(conf, 4),
            "local_compute_ms": round(local_ms, 3),
            "total_latency_ms": round(total_ms, 3),
            "error": last_error,
        }


def main():
    x = (
        np.load("test_sample.npy")
        if os.path.exists("test_sample.npy")
        else np.random.rand(1, 28, 28, 1).astype(np.float32)
    )

    live_url = os.environ.get("CLOUD_INFER_URL", "http://127.0.0.1:8000/infer")
    dead_url = os.environ.get("DEAD_CLOUD_URL", "http://127.0.0.1:8999/infer")

    print("\n" + "=" * 68)
    print("  EXTENSION D: CONNECTIVITY FAILURE & LOCAL FALLBACK SIMULATION")
    print("=" * 68)

    # Path 1: Cloud reachable
    client_up = ResilientEdgeCloudClient(live_url, timeout_s=1.0, max_retries=2)
    res_up = client_up.predict(x)
    print("\n[Scenario 1: Cloud Server UP]")
    print(f"  Selected path : {res_up['mode']}")
    print(f"  Attempts      : {res_up['attempts']}")
    print(f"  Prediction    : {res_up['prediction']} (conf={res_up['confidence']:.4f})")
    print(f"  Total latency : {res_up['total_latency_ms']:.3f} ms")

    # Path 2: Cloud unreachable (server down / network drop)
    client_down = ResilientEdgeCloudClient(dead_url, timeout_s=0.3, max_retries=2)
    res_down = client_down.predict(x)
    print("\n[Scenario 2: Cloud Server DOWN / Unreachable]")
    print(f"  Cloud error   : {res_down['error']}")
    print(f"  Selected path : {res_down['mode']}  (graceful degradation!)")
    print(f"  Attempts      : {res_down['attempts']}")
    print(f"  Prediction    : {res_down['prediction']} (conf={res_down['confidence']:.4f})")
    print(f"  Local compute : {res_down['local_compute_ms']:.3f} ms")
    print(f"  Total latency : {res_down['total_latency_ms']:.3f} ms")
    print("=" * 68)

    os.makedirs("results", exist_ok=True)
    with open("results/ext_d_resilience.json", "w", encoding="utf-8") as f:
        json.dump({"server_up": res_up, "server_down": res_down}, f, indent=2)


if __name__ == "__main__":
    main()
