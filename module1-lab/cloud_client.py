"""
cloud_client.py
Lab 1 — Step 4b: Benchmarks the cloud REST API from the client side.
Measures total round-trip time including serialisation and network.
"""
import os
import sys
import json
import time
import numpy as np
import requests

URL = os.environ.get("CLOUD_INFER_URL", "http://127.0.0.1:8000/infer")
HEALTH_URL = os.environ.get("CLOUD_HEALTH_URL", "http://127.0.0.1:8000/")
N = 100


def main():
    x = (
        np.load("test_sample.npy")
        if os.path.exists("test_sample.npy")
        else np.random.rand(1, 28, 28, 1).astype(np.float32)
    )

    payload = {"data": x.flatten().tolist()}
    payload_bytes = len(json.dumps(payload).encode("utf-8"))
    print(f"Payload size   : {payload_bytes:,} bytes  ({payload_bytes / 1024:.1f} KB)")

    # Check server
    try:
        resp = requests.get(HEALTH_URL, timeout=5)
        resp.raise_for_status()
        print("Server reachable [OK]")
    except Exception as exc:
        print(f"ERROR: start cloud_server.py first ({exc})")
        sys.exit(1)

    # Warm-up
    requests.post(URL, json=payload, timeout=10).raise_for_status()

    # Benchmark
    rtt_times, server_times = [], []
    last_json = None
    for _ in range(N):
        t0 = time.perf_counter()
        res = requests.post(URL, json=payload, timeout=10)
        rtt_times.append((time.perf_counter() - t0) * 1000.0)
        last_json = res.json()
        server_times.append(last_json["server_latency_ms"])

    rtt, srv = np.array(rtt_times), np.array(server_times)
    net = rtt - srv

    print("\n" + "=" * 50)
    print("  CLOUD INFERENCE RESULTS")
    print("=" * 50)
    print(f"  Prediction       : {last_json['prediction']}")
    print(f"  Confidence       : {last_json['confidence']:.4f}")
    print(f"  Server mean ms   : {srv.mean():.3f}")
    print(f"  Server p95 ms    : {np.percentile(srv, 95):.3f}")
    print(f"  RTT mean ms      : {rtt.mean():.3f}")
    print(f"  RTT median ms    : {np.median(rtt):.3f}")
    print(f"  RTT p95 ms       : {np.percentile(rtt, 95):.3f}")
    print(f"  Net overhead ms  : {net.mean():.3f}  (serialise+transfer)")
    print(f"  Throughput       : {1000.0 / rtt.mean():.0f} inferences/sec")
    print(f"  Payload size     : {payload_bytes:,} bytes")
    print(f"  At 30 FPS needs  : {payload_bytes * 30 / 1024:.0f} KB/s")
    print("=" * 50)
    print("  RECORD THESE VALUES IN YOUR RESULTS TABLE")

    os.makedirs("results", exist_ok=True)
    summary = {
        "n_runs": N,
        "prediction": int(last_json["prediction"]),
        "confidence": float(last_json["confidence"]),
        "server_mean_ms": float(srv.mean()),
        "server_p95_ms": float(np.percentile(srv, 95)),
        "rtt_mean_ms": float(rtt.mean()),
        "rtt_median_ms": float(np.median(rtt)),
        "rtt_p95_ms": float(np.percentile(rtt, 95)),
        "rtt_max_ms": float(rtt.max()),
        "net_overhead_mean_ms": float(net.mean()),
        "throughput_inf_per_sec": float(1000.0 / rtt.mean()),
        "payload_bytes": int(payload_bytes),
        "raw_float32_bytes": int(last_json["payload_bytes"]),
        "bandwidth_30fps_kbps": float(payload_bytes * 30 / 1024.0),
        "rtt_latencies_ms": [float(v) for v in rtt],
        "server_latencies_ms": [float(v) for v in srv],
    }
    with open("results/step4_cloud.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
