# AIML ZG535 / AML ZC421 — Lab Experiment 1: Foundations of Edge AI

**Build → Convert → Deploy → Measure → Compare**

## Setup

```powershell
# From c:\Darshan\MLOnEdge
.\edgeai_lab1\Scripts\Activate.ps1
cd module1-lab
```

## Task 1 Execution Order

1. `python build_model.py` — Trains the compact MNIST CNN (5 epochs), exports `mnist_model.keras` + `mnist_model/` SavedModel, and saves `test_sample.npy`.
2. `python convert_to_tflite.py` — Converts the trained model to `model.tflite` using dynamic-range quantization (`Optimize.DEFAULT`).
3. `python local_inference.py` — Benchmarks 100 local TFLite inferences (mean, median, p95, max latency, throughput).
4. In Terminal 1: `python cloud_server.py` — Starts the FastAPI cloud inference server on port `8000`.
   In Terminal 2: `python cloud_client.py` — Benchmarks 100 HTTP POST requests (RTT, server compute, network overhead, payload bytes, 30 FPS bandwidth).
5. `python compare_results.py` — Runs edge and cloud benchmarks back-to-back and prints the unified comparison table.

## Extensions (Section 7)

- `python ext_a_full_int8.py` — Full INT8 (weights + activations) quantization & 1,000-image accuracy check.
- `python ext_b_concurrent_cloud.py` — Concurrent cloud requests benchmark (`asyncio` + `httpx`, 1/4/8 cameras; requires `cloud_server.py` running).
- `python ext_c_fp32_vs_int8.py` — Full 10,000-image MNIST evaluation comparing FP32 vs Dynamic INT8 vs Full INT8 + 3-panel bar chart.
- `python ext_d_resilience_fallback.py` — Retry-with-local-fallback simulation (requires `cloud_server.py` running for the up-path).
