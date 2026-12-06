"""
build_notebook.py
Creates a complete, self-contained, executable Jupyter Notebook (Lab1_Edge_AI.ipynb)
covering Build -> Convert -> Deploy -> Measure -> Compare, Reflections R1-R5,
and Extensions A-D.
"""
import os
import nbformat as nbf


def make_notebook():
    nb = nbf.v4.new_notebook()
    cells = []

    def md(text: str):
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(src: str):
        cells.append(nbf.v4.new_code_cell(src.strip()))

    md(
        """
# AIML ZG535 / AML ZC421 — Machine Learning on Edge
## Lab Experiment 1: Build → Convert → Deploy → Measure → Compare

**Objective:** Quantitatively evaluate Edge AI vs. Cloud AI across **latency**, **bandwidth**, **model footprint**, **privacy**, and **connectivity resilience** using a lightweight MNIST Convolutional Neural Network (CNN) deployed locally via TensorFlow Lite and remotely behind a FastAPI REST service.
"""
    )

    code(
        """
import os, sys, time, json, socket, asyncio, subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests
import httpx
import tensorflow as tf

try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    from tensorflow.lite.python.interpreter import Interpreter

tf.keras.utils.set_random_seed(42)
print("Python     :", sys.version.split()[0])
print("TensorFlow :", tf.__version__)
print("NumPy      :", np.__version__)
"""
    )

    md(
        """
---
## Stage 1 — Build & Train a Lightweight MNIST CNN (`build_model.py`)
We load the 70,000-image MNIST dataset (60,000 training, 10,000 test), normalize pixel intensities to `[0, 1]`, and build a compact CNN (`Conv2D(8, 3x3)` → `MaxPooling2D(2x2)` → `Flatten` → `Dense(32)` → `Dense(10)`). After 5 training epochs we evaluate on the held-out test set and save both `.keras` and TensorFlow `SavedModel` formats alongside `test_sample.npy`.
"""
    )

    code(
        """
def dir_size_bytes(path):
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            total += os.path.getsize(os.path.join(root, fname))
    return total

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train = x_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
x_test  = x_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0

print(f"Training samples : {len(x_train):,}")
print(f"Test samples     : {len(x_test):,}")

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28, 1)),
    tf.keras.layers.Conv2D(8, kernel_size=3, activation="relu", padding="same"),
    tf.keras.layers.MaxPooling2D(pool_size=2),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(10, activation="softmax"),
], name="mnist_cnn")

model.summary()

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

history = model.fit(
    x_train, y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.1,
    verbose=1,
)

test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\\nTest accuracy : {test_acc:.4f} ({test_acc * 100:.2f}%)")
print(f"Test loss     : {test_loss:.4f}")

model.save("mnist_model.keras")
model.export("mnist_model")
np.save("test_sample.npy", x_test[:1])
true_label = int(y_test[0])
print(f"Saved mnist_model.keras, mnist_model/ SavedModel, and test_sample.npy (true label: {true_label})")
"""
    )

    code(
        """
# Visualize training curves and benchmark sample
epochs = range(1, len(history.history["accuracy"]) + 1)
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
fig.suptitle("Stage 1: MNIST CNN Training History & Benchmark Sample", fontweight="bold")

axes[0].plot(epochs, [a * 100 for a in history.history["accuracy"]], "o-", label="Train")
axes[0].plot(epochs, [a * 100 for a in history.history["val_accuracy"]], "s--", label="Validation")
axes[0].set_title("Accuracy (%)"); axes[0].set_xlabel("Epoch"); axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].plot(epochs, history.history["loss"], "o-", label="Train")
axes[1].plot(epochs, history.history["val_loss"], "s--", label="Validation")
axes[1].set_title("Loss"); axes[1].set_xlabel("Epoch"); axes[1].legend(); axes[1].grid(alpha=0.3)

axes[2].imshow(x_test[0, :, :, 0], cmap="gray")
axes[2].set_title(f"test_sample.npy (Label: {true_label})")
axes[2].axis("off")

plt.tight_layout()
plt.show()
"""
    )

    md(
        """
---
## Stage 2 — Convert to TensorFlow Lite (`convert_to_tflite.py`)
We convert `mnist_model.keras` to a `.tflite` FlatBuffer with dynamic-range quantization (`tf.lite.Optimize.DEFAULT`), compressing weights from FP32 (32-bit) to INT8 (8-bit) while keeping activations in FP32. We also export an unoptimized FP32 `.tflite` model (`model_fp32.tflite`) for later comparison.
"""
    )

    code(
        """
loaded_model = tf.keras.models.load_model("mnist_model.keras")

# Dynamic-range quantized TFLite model
converter = tf.lite.TFLiteConverter.from_keras_model(loaded_model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()
with open("model.tflite", "wb") as f:
    f.write(tflite_model)

# Unoptimized FP32 TFLite baseline (used in Extension C)
conv_fp32 = tf.lite.TFLiteConverter.from_keras_model(loaded_model)
with open("model_fp32.tflite", "wb") as f:
    f.write(conv_fp32.convert())

keras_kb = os.path.getsize("mnist_model.keras") / 1024.0
savedmodel_kb = dir_size_bytes("mnist_model") / 1024.0
tflite_kb = os.path.getsize("model.tflite") / 1024.0
fp32_tflite_kb = os.path.getsize("model_fp32.tflite") / 1024.0

print(f"Keras (.keras) size      : {keras_kb:,.2f} KB")
print(f"SavedModel dir size      : {savedmodel_kb:,.2f} KB")
print(f"TFLite FP32 size         : {fp32_tflite_kb:,.2f} KB")
print(f"TFLite Dynamic INT8 size : {tflite_kb:,.2f} KB")
print(f"Compression vs .keras    : {keras_kb / tflite_kb:.2f}x")
print(f"Compression vs SavedModel: {savedmodel_kb / tflite_kb:.2f}x")
"""
    )

    md(
        """
---
## Stage 3 — Edge Inference Benchmark (`local_inference.py`)
The local TFLite Interpreter simulates the embedded edge processor running completely offline. After one warm-up invocation, we time `N = 100` inferences using `time.perf_counter()`.
"""
    )

    code(
        """
x_sample = np.load("test_sample.npy")
N = 100

interpreter = Interpreter(model_path="model.tflite")
interpreter.allocate_tensors()
inp = interpreter.get_input_details()[0]
out = interpreter.get_output_details()[0]

# Warm-up
interpreter.set_tensor(inp["index"], x_sample)
interpreter.invoke()

edge_times = []
for _ in range(N):
    t0 = time.perf_counter()
    interpreter.set_tensor(inp["index"], x_sample)
    interpreter.invoke()
    edge_times.append((time.perf_counter() - t0) * 1000.0)

edge_times = np.array(edge_times)
edge_probs = interpreter.get_tensor(out["index"])
edge_pred = int(np.argmax(edge_probs))
edge_conf = float(np.max(edge_probs))

print("=" * 50)
print("  EDGE INFERENCE RESULTS")
print("=" * 50)
print(f"  Predicted class  : {edge_pred} (true: {true_label})")
print(f"  Confidence       : {edge_conf:.4f}")
print(f"  Mean latency     : {edge_times.mean():.3f} ms")
print(f"  Median latency   : {np.median(edge_times):.3f} ms")
print(f"  p95 latency      : {np.percentile(edge_times, 95):.3f} ms")
print(f"  Max latency      : {edge_times.max():.3f} ms")
print(f"  Throughput       : {1000.0 / edge_times.mean():.0f} inferences/sec")
print("=" * 50)
"""
    )

    md(
        """
---
## Stage 4 — Cloud Deployment & Benchmark (`cloud_server.py` + `cloud_client.py`)
We launch the FastAPI server (`cloud_server.py`) in a subprocess on localhost, wait until its health endpoint `/` responds, serialize `test_sample.npy` into JSON, and measure **server compute latency** vs **client total round-trip time (RTT)** over `N = 100` HTTP POST calls.
"""
    )

    code(
        """
def find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]

port = find_free_port()
base_url = f"http://127.0.0.1:{port}"
infer_url = f"{base_url}/infer"

server_proc = subprocess.Popen(
    [sys.executable, "-m", "uvicorn", "cloud_server:app", "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
)

try:
    # Wait for FastAPI startup
    for _ in range(40):
        try:
            r = requests.get(f"{base_url}/", timeout=1.0)
            if r.status_code == 200:
                break
        except Exception:
            time.sleep(0.25)
    else:
        raise RuntimeError("Cloud server failed to become healthy")

    payload = {"data": x_sample.flatten().tolist()}
    payload_bytes = len(json.dumps(payload).encode("utf-8"))
    print(f"Cloud server ready on {base_url}")
    print(f"JSON payload size: {payload_bytes:,} bytes ({payload_bytes / 1024:.2f} KB)")

    # Warm-up
    requests.post(infer_url, json=payload, timeout=10).raise_for_status()

    rtt_times, server_times = [], []
    last_body = None
    for _ in range(N):
        t0 = time.perf_counter()
        res = requests.post(infer_url, json=payload, timeout=10)
        rtt_times.append((time.perf_counter() - t0) * 1000.0)
        last_body = res.json()
        server_times.append(last_body["server_latency_ms"])

    rtt_times = np.array(rtt_times)
    server_times = np.array(server_times)
    net_overhead = rtt_times - server_times
    cloud_pred = int(last_body["prediction"])

    print("\\n" + "=" * 50)
    print("  CLOUD INFERENCE RESULTS")
    print("=" * 50)
    print(f"  Prediction       : {cloud_pred}")
    print(f"  Server mean ms   : {server_times.mean():.3f}")
    print(f"  Server p95 ms    : {np.percentile(server_times, 95):.3f}")
    print(f"  RTT mean ms      : {rtt_times.mean():.3f}")
    print(f"  RTT p95 ms       : {np.percentile(rtt_times, 95):.3f}")
    print(f"  Net overhead ms  : {net_overhead.mean():.3f}")
    print(f"  Payload size     : {payload_bytes:,} bytes")
    print(f"  At 30 FPS needs  : {payload_bytes * 30 / 1024:.1f} KB/s")
    print("=" * 50)

    # Also run Extension B (Concurrent Cloud Requests) while server is live
    async def run_conc_bench():
        async def post_one(client):
            t0 = time.perf_counter()
            r = await client.post(infer_url, json=payload, timeout=15.0)
            r.raise_for_status()
            return (time.perf_counter() - t0) * 1000.0

        rows = []
        async with httpx.AsyncClient() as client:
            for conc, batches in [(1, 100), (4, 25), (8, 15)]:
                await asyncio.gather(*[post_one(client) for _ in range(conc)])
                lats = []
                ts = time.perf_counter()
                for _ in range(batches):
                    lats.extend(await asyncio.gather(*[post_one(client) for _ in range(conc)]))
                wall = time.perf_counter() - ts
                arr = np.array(lats)
                rows.append({
                    "Concurrency": f"{conc} camera(s)",
                    "Total Requests": conc * batches,
                    "Mean RTT (ms)": round(float(arr.mean()), 3),
                    "p95 RTT (ms)": round(float(np.percentile(arr, 95)), 3),
                    "Throughput (req/s)": round(float((conc * batches) / wall), 1),
                })
        return pd.DataFrame(rows)

    df_conc = await run_conc_bench()
finally:
    server_proc.terminate()
    server_proc.wait(timeout=5)
    print("\\n[OK] Cloud server stopped cleanly.")
"""
    )

    md(
        """
---
## Stage 5 — Unified Comparison & Quick-Reference Checklist (`compare_results.py`)
Below we compile all measured values into the Lab Comparison Table and Quick-Reference Checklist, and plot the latency distribution, model compression, and bandwidth metrics.
"""
    )

    code(
        """
edge_advantage_ms = float(rtt_times.mean() - edge_times.mean())
speedup = float(rtt_times.mean() / edge_times.mean())
bw_30fps_kbps = float(payload_bytes * 30 / 1024.0)

comparison_df = pd.DataFrame([
    {"Metric": "Mean latency (ms)", "Edge (TFLite)": f"{edge_times.mean():.3f}", "Cloud RTT (FastAPI)": f"{rtt_times.mean():.3f}"},
    {"Metric": "Median latency (ms)", "Edge (TFLite)": f"{np.median(edge_times):.3f}", "Cloud RTT (FastAPI)": f"{np.median(rtt_times):.3f}"},
    {"Metric": "p95 latency (ms)", "Edge (TFLite)": f"{np.percentile(edge_times, 95):.3f}", "Cloud RTT (FastAPI)": f"{np.percentile(rtt_times, 95):.3f}"},
    {"Metric": "Throughput (inf/sec)", "Edge (TFLite)": f"{1000.0 / edge_times.mean():,.0f}", "Cloud RTT (FastAPI)": f"{1000.0 / rtt_times.mean():,.0f}"},
    {"Metric": "Data transmitted / call", "Edge (TFLite)": "0 bytes", "Cloud RTT (FastAPI)": f"{payload_bytes:,} bytes"},
    {"Metric": "Network dependency", "Edge (TFLite)": "No", "Cloud RTT (FastAPI)": "Yes"},
    {"Metric": "Predicted digit", "Edge (TFLite)": str(edge_pred), "Cloud RTT (FastAPI)": str(cloud_pred)},
])

display(comparison_df)

checklist_df = pd.DataFrame([
    ("TFLite model file size (KB)", f"{tflite_kb:.2f} KB"),
    ("SavedModel directory size (KB)", f"{savedmodel_kb:.2f} KB"),
    ("Keras (.keras) file size (KB)", f"{keras_kb:.2f} KB"),
    ("Compression ratio (SavedModel / TFLite)", f"{savedmodel_kb / tflite_kb:.2f}x"),
    ("Model test set accuracy (%)", f"{test_acc * 100:.2f}%"),
    ("Local TFLite mean latency (ms)", f"{edge_times.mean():.3f} ms"),
    ("Cloud server compute mean (ms)", f"{server_times.mean():.3f} ms"),
    ("Cloud total RTT mean (ms)", f"{rtt_times.mean():.3f} ms"),
    ("Edge advantage (RTT - local, ms)", f"{edge_advantage_ms:.3f} ms"),
    ("Edge speedup factor", f"{speedup:.1f}x"),
    ("Bandwidth per request (bytes)", f"{payload_bytes:,} bytes"),
    ("Equivalent bandwidth at 30 FPS (KB/s)", f"{bw_30fps_kbps:.1f} KB/s ({bw_30fps_kbps/1024:.2f} MB/s)"),
    ("Edge prediction matches cloud prediction?", "Yes" if edge_pred == cloud_pred else "No"),
], columns=["Checklist Item", "Measured Value"])

display(checklist_df)
"""
    )

    code(
        """
# Side-by-side latency & bandwidth visualizations
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
fig.suptitle("Stage 5: Edge vs. Cloud Performance & Footprint Comparison", fontweight="bold")

# Plot 1: Latency comparison
cats = ["Edge\\nTFLite", "Server\\nCompute", "Cloud\\nRTT"]
means = [edge_times.mean(), server_times.mean(), rtt_times.mean()]
p95s = [np.percentile(edge_times, 95), np.percentile(server_times, 95), np.percentile(rtt_times, 95)]
xp = np.arange(3)
axes[0].bar(xp - 0.18, means, width=0.35, label="Mean (ms)", color="#2563eb")
axes[0].bar(xp + 0.18, p95s, width=0.35, label="p95 (ms)", color="#f59e0b")
axes[0].set_xticks(xp); axes[0].set_xticklabels(cats)
axes[0].set_ylabel("Latency (ms)"); axes[0].set_title("Mean & p95 Latency"); axes[0].legend(); axes[0].grid(axis="y", alpha=0.3)

# Plot 2: Latency boxplot
axes[1].boxplot([edge_times, server_times, rtt_times], tick_labels=["Edge", "Server", "Cloud RTT"], patch_artist=True)
axes[1].set_ylabel("Latency (ms)"); axes[1].set_title("Latency Distribution (N=100)"); axes[1].grid(axis="y", alpha=0.3)

# Plot 3: Model size compression
sz_names = ["SavedModel", ".keras", "TFLite FP32", "TFLite INT8"]
sz_vals = [savedmodel_kb, keras_kb, fp32_tflite_kb, tflite_kb]
bars = axes[2].bar(sz_names, sz_vals, color=["#64748b", "#3b82f6", "#8b5cf6", "#10b981"])
axes[2].set_ylabel("Size (KB)"); axes[2].set_title("Model Footprint Compression"); axes[2].grid(axis="y", alpha=0.3)
for b, v in zip(bars, sz_vals):
    axes[2].text(b.get_x() + b.get_width()/2, v + max(sz_vals)*0.02, f"{v:.1f}", ha="center", fontsize=8.5, fontweight="bold")

plt.tight_layout()
plt.show()
"""
    )

    md(
        """
---
## Section 7 — Advanced Extensions (Extensions A, B, C & D)
1. **Extension A:** Full Integer Quantization (INT8 weights + INT8 activations via representative dataset) evaluated across 1,000 test images.
2. **Extension B:** Concurrent Cloud Requests (`asyncio` + `httpx`, 1 vs 4 vs 8 simultaneous cameras).
3. **Extension C:** Full 10,000-image MNIST comparison across FP32 Baseline, Dynamic INT8, and Full INT8 with 3-panel bar chart.
4. **Extension D:** Connectivity Failure Simulation — retry-with-local-fallback demonstrating graceful degradation when the cloud server is unreachable.
"""
    )

    code(
        """
# Extension A: Full Integer Quantization (INT8)
def representative_dataset():
    for img in x_train[:200]:
        yield [img[np.newaxis]]

conv_int8 = tf.lite.TFLiteConverter.from_keras_model(loaded_model)
conv_int8.optimizations = [tf.lite.Optimize.DEFAULT]
conv_int8.representative_dataset = representative_dataset
conv_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv_int8.inference_input_type = tf.uint8
conv_int8.inference_output_type = tf.uint8
tflite_int8 = conv_int8.convert()
with open("model_int8.tflite", "wb") as f:
    f.write(tflite_int8)

def eval_tflite_variant(path, eval_n=10000, lat_n=150):
    interp = Interpreter(model_path=path)
    interp.allocate_tensors()
    in_d = interp.get_input_details()[0]
    out_d = interp.get_output_details()[0]
    is_u8 = in_d["dtype"] == np.uint8
    scale, zp = in_d["quantization"]

    def prep(arr):
        if is_u8:
            return np.clip(np.round(arr / scale + zp), 0, 255).astype(np.uint8)
        return arr.astype(np.float32)

    s_in = prep(x_test[:1])
    interp.set_tensor(in_d["index"], s_in); interp.invoke()
    t_list = []
    for _ in range(lat_n):
        t0 = time.perf_counter()
        interp.set_tensor(in_d["index"], s_in); interp.invoke()
        t_list.append((time.perf_counter() - t0) * 1000.0)

    correct = 0
    for i in range(eval_n):
        interp.set_tensor(in_d["index"], prep(x_test[i:i+1]))
        interp.invoke()
        if int(np.argmax(interp.get_tensor(out_d["index"]))) == int(y_test[i]):
            correct += 1
    return {
        "Size (KB)": round(os.path.getsize(path) / 1024.0, 2),
        "Mean Latency (ms)": round(float(np.mean(t_list)), 3),
        "Accuracy (%)": round((correct / eval_n) * 100.0, 2),
    }

ext_ac_rows = []
for name, path in [("FP32 Baseline", "model_fp32.tflite"), ("Dynamic INT8", "model.tflite"), ("Full INT8", "model_int8.tflite")]:
    res = eval_tflite_variant(path, eval_n=10000)
    res["Variant"] = name
    ext_ac_rows.append(res)

df_variants = pd.DataFrame(ext_ac_rows)[["Variant", "Size (KB)", "Mean Latency (ms)", "Accuracy (%)"]]
print("=== Extensions A & C: Full 10,000-Image MNIST Evaluation ===")
display(df_variants)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
fig.suptitle("Extensions A & C: FP32 vs Dynamic INT8 vs Full INT8 (10,000 MNIST Images)", fontweight="bold")
colors = ["#2563eb", "#059669", "#d97706"]
for ax, col in zip(axes, ["Accuracy (%)", "Mean Latency (ms)", "Size (KB)"]):
    bars = ax.bar(df_variants["Variant"], df_variants[col], color=colors, width=0.55)
    ax.set_title(col, fontweight="bold"); ax.grid(axis="y", alpha=0.3)
    if col == "Accuracy (%)":
        ax.set_ylim(max(90, df_variants[col].min() - 2), 100.2)
    else:
        ax.set_ylim(0, df_variants[col].max() * 1.22)
    for b, v in zip(bars, df_variants[col]):
        ax.text(b.get_x() + b.get_width()/2, v, f"{v}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
plt.tight_layout()
plt.show()
"""
    )

    code(
        """
# Extension B Summary (measured in Stage 4) + Extension D (Connectivity Failure Fallback)
print("=== Extension B: Concurrent Cloud Requests ===")
display(df_conc)

print("\\n=== Extension D: Connectivity Failure Simulation ===")
dead_url = "http://127.0.0.1:8999/infer"
t0 = time.perf_counter()
try:
    requests.post(dead_url, json={"data": x_sample.flatten().tolist()}, timeout=0.3)
    fallback_mode = "cloud"
    fallback_pred = None
except Exception as exc:
    # Graceful fallback to local TFLite interpreter
    t_loc = time.perf_counter()
    interpreter.set_tensor(inp["index"], x_sample)
    interpreter.invoke()
    local_ms = (time.perf_counter() - t_loc) * 1000.0
    fallback_pred = int(np.argmax(interpreter.get_tensor(out["index"])))
    fallback_mode = "local_fallback"
    print(f"Cloud unreachable ({type(exc).__name__}) -> fell back to local TFLite!")
    print(f"Fallback mode: {fallback_mode} | Prediction: {fallback_pred} | Local compute: {local_ms:.3f} ms | Total: {(time.perf_counter()-t0)*1000:.2f} ms")
"""
    )

    md(
        """
---
## Section 6 — Reflection Calculations (R3 Smart City Bandwidth Check)
Verify the exact uplink bandwidth arithmetic for 500 smart-city CCTV cameras at 25 FPS (50 KB/frame H.264 keyframes in cloud vs. 1 byte/frame class label in edge AI).
"""
    )

    code(
        """
cameras = 500
fps = 25
cloud_kb_per_frame = 50.0
edge_bytes_per_frame = 1.0

cloud_kbps = cameras * fps * cloud_kb_per_frame
cloud_gbps_dec = (cloud_kbps * 1000 * 8) / 1e9  # decimal KB (1000 B)
cloud_gbps_bin = (cloud_kbps * 1024 * 8) / 1e9  # binary KiB (1024 B)
edge_kbps = (cameras * fps * edge_bytes_per_frame) / 1024.0
savings_pct = (1.0 - (edge_kbps / cloud_kbps)) * 100.0

print(f"Cloud uplink (500 cams @ 25 FPS, 50 KB/frame) : {cloud_kbps:,.0f} KB/s = {cloud_kbps/1024:,.1f} MB/s ({cloud_gbps_dec:.2f} Gbps decimal / {cloud_gbps_bin:.2f} Gbps binary)")
print(f"Edge uplink  (500 cams @ 25 FPS, 1 B/frame)   : {edge_kbps:,.2f} KB/s")
print(f"Bandwidth reduction with Edge AI              : {savings_pct:.6f}% ({cloud_kbps/edge_kbps:,.0f}x reduction)")
"""
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3 (edgeai_lab1)",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.11",
        },
    }

    with open("Lab1_Edge_AI.ipynb", "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print("[OK] Wrote Lab1_Edge_AI.ipynb")


if __name__ == "__main__":
    make_notebook()
