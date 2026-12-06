"""
generate_charts_and_captures.py
Creates publication-quality matplotlib charts from actual JSON results
and renders clean PNG terminal-output screenshots from captured logs.
"""
import os
import re
import json
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[mK]")


def clean_log_lines(raw_lines):
    cleaned = []
    skip_next_ps = False
    for ln in raw_lines:
        ln = ANSI_RE.sub("", ln).rstrip("\r\n")
        if ln.startswith("..\\edgeai_lab1\\Scripts\\python.exe :") or ln.startswith("At line:1 char:"):
            skip_next_ps = True
            continue
        if skip_next_ps and (
            ln.strip().startswith("+ ")
            or "CategoryInfo" in ln
            or "FullyQualifiedErrorId" in ln
            or ln.strip() == ""
        ):
            continue
        skip_next_ps = False
        if any(
            noisy in ln
            for noisy in [
                "oneDNN custom operations",
                "operations are on. You may see",
                "different computation orders",
                "TF_ENABLE_ONEDNN_OPTS",
                "to use available CPU instructions",
                "To enable the following instructions",
                "rebuild TensorFlow with the appropriate",
                "I tensorflow/core/",
                "I tensorflow/cc/",
                "I tensorflow/compiler/",
                "cpu_feature_guard",
                "tf_tfl_flatbuffer_helpers",
                "mlir_graph_optimization_pass",
                "WARNING: All log messages",
                "UserWarning:",
                "_INTERPRETER_DELETION_WARNING",
                "See the [migration guide]",
                "TF 2.20. Please use",
                "for details.",
                "warnings.warn(",
                "Saved artifact at 'C:\\Users",
                "args_0 (POSITIONAL_ONLY)",
                "Output Type:",
                "Captures:",
                "TensorSpec(shape=",
                "* Endpoint 'serve'",
                "The following endpoints are available",
                "statistics for quantized",
                "continuing anyway",
                "fully_quantize:",
                "tf.lite.Interpreter is deprecated",
                "STDERR",
                "Local\\Temp\\tmp",
                "microseconds.",
                "MLIR_CRASH_REPRODUCER_DIRECTORY",
            ]
        ):
            continue
        # Keep only final 844/844 summary line per epoch in Keras logs
        if "/844 " in ln and "844/844" not in ln:
            continue
        if "/844" in ln and "val_accuracy" not in ln:
            continue
        cleaned.append(ln)
    return cleaned


def render_terminal_png(title: str, command: str, log_path: str, out_png: str, max_lines: int = 52):
    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8-sig", errors="replace") as f:
            raw_lines = f.readlines()
        filtered = clean_log_lines(raw_lines)
    else:
        filtered = [f"[Log not found: {log_path}]"]

    # Collapse consecutive blank lines
    compact = []
    for ln in filtered:
        if ln.strip() == "" and (not compact or compact[-1].strip() == ""):
            continue
        compact.append(ln)
    filtered = compact

    if len(filtered) > max_lines:
        head = filtered[:18]
        tail = filtered[-(max_lines - 19) :]
        filtered = head + ["  ... (condensed for display) ..."] + tail

    wrapped = [f"$ {command}", ""]
    for ln in filtered:
        if len(ln) <= 108:
            wrapped.append(ln)
        else:
            for i in range(0, len(ln), 108):
                wrapped.append(ln[i : i + 108])
    lines = wrapped

    try:
        font = ImageFont.truetype("consola.ttf", 15)
        title_font = ImageFont.truetype("segoeuib.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
        title_font = ImageFont.load_default()

    char_w = 9
    line_h = 21
    max_len = max([len(l) for l in lines] + [len(title) + 10, 72])
    width = min(max(780, max_len * char_w + 48), 1120)
    header_h = 38
    height = header_h + 24 + len(lines) * line_h

    img = Image.new("RGB", (width, height), "#0f172a")
    draw = ImageDraw.Draw(img)

    # Window title bar
    draw.rectangle([0, 0, width, header_h], fill="#1e293b")
    draw.ellipse([14, 12, 26, 24], fill="#ef4444")
    draw.ellipse([34, 12, 46, 24], fill="#f59e0b")
    draw.ellipse([54, 12, 66, 24], fill="#10b981")
    draw.text((80, 10), title, fill="#e2e8f0", font=title_font)

    y = header_h + 12
    for idx, line in enumerate(lines):
        color = "#e2e8f0"
        if idx == 0:
            color = "#38bdf8"
        elif "[OK]" in line or "Test accuracy" in line or "Edge speedup" in line:
            color = "#34d399"
        elif "ERROR" in line or "ConnectionError" in line or "fallback" in line.lower():
            color = "#fbbf24"
        elif line.strip().startswith("===") or line.strip().startswith("---"):
            color = "#94a3b8"
        draw.text((20, y), line[:124], fill=color, font=font)
        y += line_h

    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    img.save(out_png)


def make_charts():
    os.makedirs("results", exist_ok=True)

    # 1. Step 1 Training Curves + Test Sample
    with open("results/step1_build.json", "r", encoding="utf-8") as f:
        s1 = json.load(f)
    hist = s1["history"]
    epochs = list(range(1, len(hist["accuracy"]) + 1))
    sample = np.load("test_sample.npy")[0, :, :, 0]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    fig.suptitle("Step 1: MNIST CNN Training & Test Sample Verification", fontsize=13, fontweight="bold")

    axes[0].plot(epochs, [v * 100 for v in hist["accuracy"]], "o-", label="Train Acc", color="#2563eb", lw=2)
    axes[0].plot(epochs, [v * 100 for v in hist["val_accuracy"]], "s--", label="Val Acc", color="#059669", lw=2)
    axes[0].set_title("Model Accuracy (%)", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_xticks(epochs)
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    axes[1].plot(epochs, hist["loss"], "o-", label="Train Loss", color="#dc2626", lw=2)
    axes[1].plot(epochs, hist["val_loss"], "s--", label="Val Loss", color="#d97706", lw=2)
    axes[1].set_title("Categorical Cross-Entropy Loss", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].set_xticks(epochs)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    axes[2].imshow(sample, cmap="gray")
    axes[2].set_title(f"Benchmark Sample (True Label: {s1['test_sample_true_label']})", fontweight="bold")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig("results/fig1_training_curves.png", dpi=180)
    plt.close(fig)

    # 2. Step 5 Latency Comparison (Edge vs Cloud Server vs Cloud RTT)
    with open("results/step5_compare.json", "r", encoding="utf-8") as f:
        s5 = json.load(f)

    e_lat = np.array(s5["edge"]["latencies_ms"])
    c_lat = np.array(s5["cloud"]["latencies_ms"])
    s_lat = np.array(s5["cloud"]["server_latencies_ms"])

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    fig.suptitle("Step 5: Edge TFLite vs Localhost Cloud API Latency (N = 100)", fontsize=13, fontweight="bold")

    cats = ["Local Edge\n(TFLite)", "Cloud Server\nCompute Only", "Cloud Total\nRTT (HTTP+JSON)"]
    means = [e_lat.mean(), s_lat.mean(), c_lat.mean()]
    p95s = [np.percentile(e_lat, 95), np.percentile(s_lat, 95), np.percentile(c_lat, 95)]
    x_pos = np.arange(len(cats))
    w = 0.35

    b1 = axes[0].bar(x_pos - w / 2, means, width=w, label="Mean (ms)", color="#2563eb", edgecolor="#0f172a")
    b2 = axes[0].bar(x_pos + w / 2, p95s, width=w, label="p95 (ms)", color="#f59e0b", edgecolor="#0f172a")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(cats)
    axes[0].set_ylabel("Latency (ms)")
    axes[0].set_title("Mean vs p95 Latency Breakdown", fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].set_ylim(0, max(p95s) * 1.25)
    axes[0].legend()
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + max(p95s) * 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    axes[1].boxplot([e_lat, s_lat, c_lat], tick_labels=["Edge TFLite", "Server Compute", "Cloud RTT"], patch_artist=True,
                    boxprops=dict(facecolor="#dbeafe", color="#1d4ed8"),
                    medianprops=dict(color="#dc2626", linewidth=2))
    axes[1].set_title("Latency Distribution & Jitter (100 Runs)", fontweight="bold")
    axes[1].set_ylabel("Latency (ms)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig("results/fig2_edge_vs_cloud_latency.png", dpi=180)
    plt.close(fig)

    # 3. Compression & Bandwidth Chart
    with open("results/step2_convert.json", "r", encoding="utf-8") as f:
        s2 = json.load(f)
    ext_a_path = "results/ext_a_full_int8.json"
    ext_a = json.load(open(ext_a_path, encoding="utf-8")) if os.path.exists(ext_a_path) else None

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    fig.suptitle("Model Compression & Cloud Network Bandwidth Cost", fontsize=13, fontweight="bold")

    size_labels = ["SavedModel\nDirectory", "Keras\n(.keras)", "Dynamic INT8\n(.tflite)"]
    size_vals = [s2["savedmodel_size_kb"], s2["keras_size_kb"], s2["tflite_size_kb"]]
    size_colors = ["#64748b", "#3b82f6", "#10b981"]
    if ext_a:
        size_labels.append("Full INT8\n(.tflite)")
        size_vals.append(ext_a["full_int8"]["size_kb"])
        size_colors.append("#f59e0b")

    sb = axes[0].bar(size_labels, size_vals, color=size_colors, edgecolor="#0f172a", width=0.55)
    axes[0].set_title("Artifact Size Comparison (KB)", fontweight="bold")
    axes[0].set_ylabel("Size (KB)")
    axes[0].set_ylim(0, max(size_vals) * 1.18)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, v in zip(sb, size_vals):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + max(size_vals) * 0.02, f"{v:.1f} KB", ha="center", va="bottom", fontsize=9, fontweight="bold")

    payload_kb = s5["cloud"]["payload_bytes"] / 1024.0
    bw_labels = ["Edge Local\n(1 or 30 FPS)", "Cloud 1 FPS\n(MNIST JSON)", "Cloud 30 FPS\n(MNIST JSON)"]
    bw_vals = [0.0, payload_kb, payload_kb * 30.0]
    bb = axes[1].bar(bw_labels, bw_vals, color=["#10b981", "#3b82f6", "#dc2626"], edgecolor="#0f172a", width=0.5)
    axes[1].set_title("Uplink Bandwidth Consumption (KB/s)", fontweight="bold")
    axes[1].set_ylabel("Bandwidth (KB/s)")
    axes[1].set_ylim(0, max(bw_vals) * 1.2)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, v in zip(bb, bw_vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + max(bw_vals) * 0.02, f"{v:.1f} KB/s", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig("results/fig3_size_and_bandwidth.png", dpi=180)
    plt.close(fig)

    # 4. Extension B Concurrency Chart
    if os.path.exists("results/ext_b_concurrent.json"):
        ext_b = json.load(open("results/ext_b_concurrent.json", encoding="utf-8"))
        concs = [f"{r['concurrency']} cam(s)" for r in ext_b]
        mean_rtts = [r["per_req_mean_ms"] for r in ext_b]
        p95_rtts = [r["per_req_p95_ms"] for r in ext_b]
        tputs = [r["total_throughput_req_s"] for r in ext_b]

        fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.0))
        fig.suptitle("Extension B: Cloud Endpoint Scaling Under Concurrent Requests", fontsize=13, fontweight="bold")

        x_p = np.arange(len(concs))
        axes[0].bar(x_p - 0.18, mean_rtts, width=0.35, label="Mean RTT (ms)", color="#2563eb")
        axes[0].bar(x_p + 0.18, p95_rtts, width=0.35, label="p95 RTT (ms)", color="#f97316")
        axes[0].set_xticks(x_p)
        axes[0].set_xticklabels(concs)
        axes[0].set_ylabel("Per-Request Latency (ms)")
        axes[0].set_title("Per-Request Latency vs Concurrency", fontweight="bold")
        axes[0].grid(axis="y", linestyle="--", alpha=0.4)
        axes[0].legend()

        tb = axes[1].bar(concs, tputs, color="#059669", width=0.45)
        axes[1].set_ylabel("Total Throughput (req/s)")
        axes[1].set_title("Aggregate Server Throughput", fontweight="bold")
        axes[1].set_ylim(0, max(tputs) * 1.2)
        axes[1].grid(axis="y", linestyle="--", alpha=0.4)
        for bar, v in zip(tb, tputs):
            axes[1].text(bar.get_x() + bar.get_width() / 2, v + max(tputs) * 0.02, f"{v:.1f} req/s", ha="center", va="bottom", fontsize=9, fontweight="bold")

        plt.tight_layout()
        plt.savefig("results/fig4_ext_b_concurrency.png", dpi=180)
        plt.close(fig)


def make_terminal_captures():
    os.makedirs("screenshots/task1", exist_ok=True)
    # Build combined clean extensions log
    ext_parts = []
    for lp in ["results/ext_a.log", "results/ext_b.log", "results/ext_c.log", "results/ext_d.log"]:
        if os.path.exists(lp):
            with open(lp, "r", encoding="utf-8-sig", errors="replace") as f:
                ext_parts.extend(clean_log_lines(f.readlines()))
    if ext_parts:
        with open("results/extensions.log", "w", encoding="utf-8") as f:
            f.write("\n".join(ext_parts))

    captures = [
        ("Step 1 — Train MNIST CNN (build_model.py)", "python build_model.py", "results/step1_build.log", "screenshots/task1/step1_build_model.png"),
        ("Step 2 — Convert to TFLite (convert_to_tflite.py)", "python convert_to_tflite.py", "results/step2_convert.log", "screenshots/task1/step2_convert_tflite.png"),
        ("Step 3 — Local Edge Inference (local_inference.py)", "python local_inference.py", "results/step3_edge.log", "screenshots/task1/step3_local_inference.png"),
        ("Step 4 — Cloud Client Benchmark (cloud_client.py)", "python cloud_client.py", "results/step4_cloud.log", "screenshots/task1/step4_cloud_client.png"),
        ("Step 5 — Edge vs Cloud Comparison (compare_results.py)", "python compare_results.py", "results/step5_compare.log", "screenshots/task1/step5_compare_results.png"),
        ("Extensions A–D — Quantization, Concurrency & Resilience", "python ext_a..d", "results/extensions.log", "screenshots/task1/extensions_output.png"),
    ]
    for title, cmd, logp, outp in captures:
        if os.path.exists(logp):
            render_terminal_png(title, cmd, logp, outp, max_lines=68)


if __name__ == "__main__":
    make_charts()
    make_terminal_captures()
    print("[OK] Generated charts in results/ and terminal screenshots in screenshots/task1/")
