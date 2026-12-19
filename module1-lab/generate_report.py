"""
generate_report.py
Builds Lab1_Report.html from actual measured JSON outputs and screenshots,
then renders Lab1_Report.pdf via headless Microsoft Edge.
"""
import os
import json
import html
import shutil
import subprocess


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def fmt_num(val, decimals=3):
    return f"{val:.{decimals}f}"


def build_html():
    cfg = load_json("report_config.json")
    s1 = load_json("results/step1_build.json")
    s2 = load_json("results/step2_convert.json")
    s3 = load_json("results/step3_edge.json")
    s4 = load_json("results/step4_cloud.json")
    s5 = load_json("results/step5_compare.json")
    ext_a = load_json("results/ext_a_full_int8.json")
    ext_b = load_json("results/ext_b_concurrent.json")
    ext_c = load_json("results/ext_c_fp32_vs_int8.json")
    ext_d = load_json("results/ext_d_resilience.json")

    student_name = html.escape(cfg["student_name"])
    bits_id = html.escape(cfg["bits_id"])
    email = html.escape(cfg.get("email", ""))
    course_name = html.escape(cfg["course_name"])
    assignment_title = html.escape(cfg["assignment_title"])
    email_row = f"  <tr><td>Email</td><td>{email}</td></tr>\n" if email else ""
    s5_net_overhead_ms = s5["cloud"]["rtt_mean_ms"] - s5["cloud"]["server_mean_ms"]
    full_vs_fp32_ms = ext_c[2]["mean_ms"] - ext_c[0]["mean_ms"] if len(ext_c) >= 3 else 0.0
    full_vs_dyn_ms = ext_c[2]["mean_ms"] - ext_c[1]["mean_ms"] if len(ext_c) >= 3 else 0.0

    # Compute R3 bandwidth numbers
    cams = 500
    fps = 25
    kf_kb = 50.0
    cloud_kbps = cams * fps * kf_kb
    cloud_mbps_bytes = cloud_kbps / 1024.0
    cloud_gbps_dec = (cloud_kbps * 1000 * 8) / 1e9
    cloud_gbps_bin = (cloud_kbps * 1024 * 8) / 1e9
    edge_bps = cams * fps * 1.0
    edge_kbps = edge_bps / 1024.0
    bw_savings_pct = (1.0 - (edge_kbps / cloud_kbps)) * 100.0
    bw_reduction_x = cloud_kbps / edge_kbps

    # Build Task 2 HTML blocks
    t2_dir = cfg.get("task2_screenshots_dir", "screenshots/task2")
    os.makedirs(t2_dir, exist_ok=True)
    t2_blocks = []
    for item in cfg["task2_items"]:
        img_files = [item["filename"]] + item.get("extra_filenames", [])
        media_parts = []
        for fn in img_files:
            img_rel = f"{t2_dir}/{fn}".replace("\\", "/")
            if os.path.exists(img_rel):
                img_cls = "phone-shot" if "mobile_inference" in fn else "shot"
                media_parts.append(f'<img src="{img_rel}" alt="{html.escape(item["title"])}" class="{img_cls}" />')
            else:
                media_parts.append(f"""
                <div class="placeholder-box">
                  <div class="ph-title">Screenshot Placeholder — Figure {html.escape(item["id"])}</div>
                  <div class="ph-sub">Place your captured image at: <code>module1-lab/{html.escape(img_rel)}</code> and re-run <code>python generate_report.py</code></div>
                </div>
                """)
        media_html = "\n".join(media_parts)
        t2_blocks.append(
            f"""
            <div class="figure-card avoid-break">
              <h4>Figure {html.escape(item["id"])}: {html.escape(item["title"])}</h4>
              <p class="caption">{html.escape(item["description"])}</p>
              {media_html}
            </div>
            """
        )
    task2_html = "\n".join(t2_blocks)

    ext_b_rows = "\n".join(
        f"""
        <tr>
          <td>{r['concurrency']} camera(s)</td>
          <td>{r['total_requests']}</td>
          <td>{r['per_req_mean_ms']:.3f} ms</td>
          <td>{r['per_req_median_ms']:.3f} ms</td>
          <td>{r['per_req_p95_ms']:.3f} ms</td>
          <td>{r['total_throughput_req_s']:.1f} req/s</td>
        </tr>
        """
        for r in ext_b
    )

    ext_c_rows = "\n".join(
        f"""
        <tr>
          <td>{html.escape(v['label'])}</td>
          <td>{v['size_kb']:.2f} KB</td>
          <td>{v['mean_ms']:.3f} ms</td>
          <td>{v['p95_ms']:.3f} ms</td>
          <td>{v['accuracy_pct']:.2f}% ({v['correct']:,} / {v['total']:,})</td>
        </tr>
        """
        for v in ext_c
    )

    page_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>Lab Experiment 1 Report — Foundations of Edge AI</title>
<style>
  @page {{
    size: A4;
    margin: 15mm 14mm 16mm 14mm;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", Arial, sans-serif;
    color: #0f172a;
    line-height: 1.48;
    font-size: 10.2pt;
    margin: 0;
    padding: 0;
  }}
  .header-banner {{
    border-top: 5px solid #1e3a8a;
    border-bottom: 2px solid #cbd5e1;
    padding: 12px 0 10px 0;
    margin-bottom: 14px;
  }}
  .inst {{ font-size: 9.5pt; font-weight: 700; color: #1e3a8a; letter-spacing: 0.4px; text-transform: uppercase; }}
  .dept {{ font-size: 9pt; color: #475569; margin-bottom: 6px; }}
  h1 {{ font-size: 17pt; margin: 4px 0 4px 0; color: #0f172a; }}
  .subtitle {{ font-size: 11pt; color: #1d4ed8; font-weight: 600; margin: 0; }}
  h2 {{
    font-size: 12.5pt;
    color: #1e3a8a;
    border-bottom: 1.5px solid #e2e8f0;
    padding-bottom: 4px;
    margin-top: 18px;
    margin-bottom: 8px;
    page-break-after: avoid;
  }}
  h3 {{ font-size: 10.8pt; color: #0f172a; margin: 12px 0 4px 0; page-break-after: avoid; }}
  h4 {{ font-size: 10pt; color: #1e293b; margin: 6px 0 4px 0; }}
  p {{ margin: 5px 0 8px 0; }}
  ul {{ margin: 4px 0 8px 18px; padding: 0; }}
  li {{ margin-bottom: 3px; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 8px 0 12px 0;
    font-size: 9.4pt;
    page-break-inside: avoid;
  }}
  th, td {{
    border: 1px solid #cbd5e1;
    padding: 6px 8px;
    text-align: left;
    vertical-align: top;
  }}
  th {{ background-color: #f1f5f9; font-weight: 700; color: #0f172a; }}
  tr:nth-child(even) td {{ background-color: #f8fafc; }}
  .meta-table td:first-child {{ width: 28%; font-weight: 700; background-color: #f8fafc; }}
  .highlight-box {{
    background: #eff6ff;
    border-left: 4px solid #2563eb;
    padding: 8px 11px;
    margin: 8px 0 12px 0;
    font-size: 9.6pt;
    page-break-inside: avoid;
  }}
  .figure-card {{
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 8px 10px;
    margin: 10px 0;
    background: #ffffff;
  }}
  .avoid-break {{ page-break-inside: avoid; }}
  .page-break {{ page-break-before: always; }}
  .caption {{ font-size: 9pt; color: #475569; margin: 2px 0 7px 0; }}
  img.shot {{
    max-width: 100%;
    height: auto;
    display: block;
    margin: 4px auto;
    border: 1px solid #cbd5e1;
    border-radius: 4px;
  }}
  img.phone-shot {{
    max-height: 480px;
    max-width: 100%;
    width: auto;
    height: auto;
    display: block;
    margin: 6px auto;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
  }}
  img.term {{
    max-width: 96%;
    max-height: 360px;
    width: auto;
    height: auto;
    display: block;
    margin: 4px auto;
    border-radius: 5px;
  }}
  code {{
    font-family: Consolas, monospace;
    background: #f1f5f9;
    padding: 1px 4px;
    border-radius: 3px;
    font-size: 8.8pt;
  }}
  .placeholder-box {{
    border: 2px dashed #94a3b8;
    background: #f8fafc;
    border-radius: 6px;
    padding: 26px 14px;
    text-align: center;
    color: #475569;
  }}
  .ph-title {{ font-weight: 700; font-size: 10pt; color: #334155; margin-bottom: 4px; }}
  .ph-sub {{ font-size: 8.8pt; }}
  .badge {{
    display: inline-block;
    padding: 1px 7px;
    border-radius: 10px;
    font-size: 8.5pt;
    font-weight: 700;
  }}
  .badge-edge {{ background: #dcfce7; color: #166534; }}
  .badge-cloud {{ background: #fee2e2; color: #991b1b; }}
  .badge-fog {{ background: #fef3c7; color: #92400e; }}
  .qa-card {{
    border-left: 3px solid #1e3a8a;
    padding-left: 10px;
    margin: 10px 0;
    page-break-inside: avoid;
  }}
</style>
</head>
<body>

<div class="header-banner">
  <div class="inst">Birla Institute of Technology &amp; Science, Pilani</div>
  <div class="dept">Work Integrated Learning Programmes Division &nbsp;|&nbsp; {course_name}</div>
  <h1>LAB EXPERIMENT 1</h1>
  <p class="subtitle">Build &rarr; Convert &rarr; Deploy &rarr; Compare: The Foundations of Edge AI</p>
</div>

<table class="meta-table">
  <tr><td>Name</td><td>{student_name}</td></tr>
  <tr><td>BITS ID</td><td>{bits_id}</td></tr>
{email_row}  <tr><td>Course Name</td><td>{course_name}</td></tr>
  <tr><td>Lab Assignment</td><td>{assignment_title}</td></tr>
</table>

<table>
  <tr><th>Field</th><th>Details</th></tr>
  <tr><td>Module</td><td>Module 1 — Foundations of Edge AI</td></tr>
  <tr><td>Lab Number</td><td>Experiment 1 (EC-1)</td></tr>
  <tr><td>Tools Used</td><td>Python 3.11.8, TensorFlow { "2.20.0" }, FastAPI, Uvicorn, Requests, HTTPX, NumPy, Matplotlib</td></tr>
  <tr><td>Lab Type</td><td>Build &bull; Convert &bull; Deploy &bull; Measure &bull; Compare</td></tr>
  <tr><td>Primary Concept</td><td>Edge AI vs. Cloud AI — Latency, Bandwidth, Privacy, Connectivity</td></tr>
</table>

<h2>Task 1: Build &rarr; Convert &rarr; Deploy &rarr; Measure &rarr; Compare</h2>

<h3>1. Implementation Methodology</h3>
<p>
  This experiment implements the end-to-end Edge AI lifecycle using the 70,000-sample MNIST handwritten digit dataset (60,000 training images, 10,000 test images, 28&times;28 grayscale) across five sequential stages:
</p>
<ul>
  <li><strong>Step 1 — Cloud Training (<code>build_model.py</code>):</strong> Trains a compact CNN (<code>Conv2D(8, 3&times;3, relu, same) &rarr; MaxPooling2D(2&times;2) &rarr; Flatten &rarr; Dense(32, relu) &rarr; Dense(10, softmax)</code>, {s1["total_params"]:,} trainable parameters) for 5 epochs with Adam and sparse categorical cross-entropy. Exports both <code>mnist_model.keras</code> and TensorFlow <code>SavedModel</code> (<code>mnist_model/</code>), plus <code>test_sample.npy</code> (true digit label: <strong>{s1["test_sample_true_label"]}</strong>).</li>
  <li><strong>Step 2 — TFLite Conversion &amp; Quantization (<code>convert_to_tflite.py</code>):</strong> Compiles the Keras model into a flat memory-mapped FlatBuffer (<code>model.tflite</code>) using <code>tf.lite.Optimize.DEFAULT</code> (dynamic-range quantization: FP32 weights compressed to INT8, activations kept in FP32).</li>
  <li><strong>Step 3 — Edge Inference Benchmark (<code>local_inference.py</code>):</strong> Loads <code>model.tflite</code> via the TFLite Interpreter (XNNPACK CPU delegate), executes one warm-up invocation, and measures 100 offline inferences using <code>time.perf_counter()</code>.</li>
  <li><strong>Step 4 — Cloud Inference Simulation (<code>cloud_server.py</code> + <code>cloud_client.py</code>):</strong> Hosts the exact same <code>model.tflite</code> behind a FastAPI REST endpoint (<code>/infer</code>) on localhost and sends 100 JSON-serialized HTTP POST requests, separating server-side compute latency from total round-trip time (RTT).</li>
  <li><strong>Step 5 — Unified Comparison (<code>compare_results.py</code>):</strong> Executes both edge and cloud benchmarks back-to-back on the identical test sample to quantify latency, throughput, bandwidth, and prediction consistency.</li>
</ul>

<div class="highlight-box">
  <strong>Lower-Bound Note:</strong> Hosting FastAPI on loopback (<code>127.0.0.1:8000</code>) eliminates WAN routing, DNS lookup, TLS handshake, and cross-country propagation (typically 50–500 ms). The measured RTT overhead ({s5_net_overhead_ms:.3f} ms in Step 5; {s4["net_overhead_mean_ms"]:.3f} ms in Step 4) is purely JSON serialization, HTTP framing, and local TCP loopback—making the observed edge speedup a strict lower bound relative to real cloud deployment.
</div>

<h3>2. Execution Outputs &amp; Visualizations (Task 1)</h3>

<div class="figure-card avoid-break">
  <h4>Figure 1.1: Step 1 — MNIST CNN Training Terminal Output (<code>build_model.py</code>)</h4>
  <p class="caption">Model summary ({s1["total_params"]:,} parameters), 5-epoch training progression (validation accuracy reaching {s1["history"]["val_accuracy"][-1]*100:.2f}%), and held-out test evaluation ({s1["test_accuracy"]*100:.2f}%).</p>
  <img src="screenshots/task1/step1_build_model.png" alt="Step 1 Build Output" class="term" />
</div>

<div class="figure-card avoid-break">
  <h4>Figure 1.2: Training &amp; Validation Curves and Benchmark Input Sample</h4>
  <p class="caption">Accuracy and loss convergence across 5 epochs alongside <code>test_sample.npy</code> (true class: {s1["test_sample_true_label"]}).</p>
  <img src="results/fig1_training_curves.png" alt="Training Curves" class="shot" />
</div>

<div class="figure-card avoid-break">
  <h4>Figure 1.3: Step 2 &amp; Step 3 — TFLite Conversion and Local Edge Inference Outputs</h4>
  <p class="caption">Dynamic-range quantization shrinks the SavedModel from {s2["savedmodel_size_kb"]:.1f} KB to {s2["tflite_size_kb"]:.1f} KB ({s2["compression_vs_savedmodel"]:.2f}&times;), achieving {s3["mean_ms"]:.3f} ms mean edge latency.</p>
  <img src="screenshots/task1/step2_convert_tflite.png" alt="Step 2 Output" class="term" />
  <img src="screenshots/task1/step3_local_inference.png" alt="Step 3 Output" class="term" />
</div>

<div class="figure-card avoid-break">
  <h4>Figure 1.4: Step 4 &amp; Step 5 — Cloud Client Benchmark and Unified Edge vs. Cloud Comparison</h4>
  <p class="caption">JSON payload transmission ({s4["payload_bytes"]:,} bytes/request) adds {s4["net_overhead_mean_ms"]:.3f} ms serialization/HTTP overhead over {s4["server_mean_ms"]:.3f} ms server compute.</p>
  <img src="screenshots/task1/step4_cloud_client.png" alt="Step 4 Cloud Output" class="term" />
  <img src="screenshots/task1/step5_compare_results.png" alt="Step 5 Compare Output" class="term" />
</div>

<div class="figure-card avoid-break">
  <h4>Figure 1.5: Latency Distribution, Artifact Compression &amp; Bandwidth Cost</h4>
  <p class="caption">Left: Mean vs. p95 latency and jitter across 100 runs. Right: Model size reduction and uplink bandwidth comparison at 1 FPS vs. 30 FPS.</p>
  <img src="results/fig2_edge_vs_cloud_latency.png" alt="Latency Comparison" class="shot" />
  <img src="results/fig3_size_and_bandwidth.png" alt="Size and Bandwidth" class="shot" />
</div>

<div class="page-break"></div>

<h3>3. Recorded Experimental Results (Section 5 Tables)</h3>

<table>
  <tr>
    <th>Measurement Scenario</th>
    <th>Measured Value</th>
    <th>Network?</th>
    <th>Notes</th>
  </tr>
  <tr>
    <td>Local TFLite inference (edge — Step 5 / Step 3)</td>
    <td><strong>{s5["edge"]["mean_ms"]:.3f} ms</strong> (Step 3 standalone: {s3["mean_ms"]:.3f} ms)</td>
    <td>No</td>
    <td>Pure on-device XNNPACK CPU compute (p95: {s5["edge"]["p95_ms"]:.3f} ms)</td>
  </tr>
  <tr>
    <td>Cloud server compute only</td>
    <td><strong>{s5["cloud"]["server_mean_ms"]:.3f} ms</strong></td>
    <td>Server</td>
    <td>Returned inside JSON response body (p95: {s5["cloud"]["server_p95_ms"]:.3f} ms)</td>
  </tr>
  <tr>
    <td>Cloud total round-trip (RTT)</td>
    <td><strong>{s5["cloud"]["rtt_mean_ms"]:.3f} ms</strong></td>
    <td>Yes (loopback)</td>
    <td>JSON serialize + HTTP POST + compute + response parse (p95: {s5["cloud"]["rtt_p95_ms"]:.3f} ms)</td>
  </tr>
  <tr>
    <td>Edge advantage (RTT &minus; local)</td>
    <td><strong>{s5["edge_advantage_ms"]:.3f} ms</strong></td>
    <td>&mdash;</td>
    <td>Serialization + local HTTP/TCP overhead eliminated by edge inference</td>
  </tr>
  <tr>
    <td>Bandwidth per request (bytes)</td>
    <td><strong>{s5["cloud"]["payload_bytes"]:,} bytes</strong> ({s5["cloud"]["payload_bytes"]/1024:.2f} KB)</td>
    <td>&mdash;</td>
    <td>784 floats serialized as JSON (vs. {s4["raw_float32_bytes"]:,} B raw FP32; 0 B on edge)</td>
  </tr>
</table>

<h4>Unified Side-by-Side Comparison (Step 5: N = 100 Runs)</h4>
<table>
  <tr><th>Metric</th><th>Edge (TFLite Local)</th><th>Cloud RTT (FastAPI Loopback)</th></tr>
  <tr><td>Mean latency (ms)</td><td>{s5["edge"]["mean_ms"]:.3f} ms</td><td>{s5["cloud"]["rtt_mean_ms"]:.3f} ms</td></tr>
  <tr><td>Median latency (ms)</td><td>{s5["edge"]["median_ms"]:.3f} ms</td><td>{s5["cloud"]["rtt_median_ms"]:.3f} ms</td></tr>
  <tr><td>p95 latency (ms)</td><td>{s5["edge"]["p95_ms"]:.3f} ms</td><td>{s5["cloud"]["rtt_p95_ms"]:.3f} ms</td></tr>
  <tr><td>Throughput (inferences/sec)</td><td>{s5["edge"]["throughput_inf_per_sec"]:,.0f} inf/s</td><td>{s5["cloud"]["throughput_inf_per_sec"]:,.0f} inf/s</td></tr>
  <tr><td>Data transmitted per call</td><td>0 bytes</td><td>{s5["cloud"]["payload_bytes"]:,} bytes</td></tr>
  <tr><td>Network required</td><td>No</td><td>Yes</td></tr>
  <tr><td>Predicted class (confidence)</td><td>{s5["edge"]["prediction"]} ({s5["edge"]["confidence"]:.4f})</td><td>{s5["cloud"]["prediction"]} ({s5["cloud"]["confidence"]:.4f})</td></tr>
</table>

<h4>Quick-Reference Checklist</h4>
<table>
  <tr><th>Item Recorded</th><th>Measured Value</th></tr>
  <tr><td>TFLite model file size (KB)</td><td>{s2["tflite_size_kb"]:.2f} KB</td></tr>
  <tr><td>SavedModel directory size (KB) / Keras (.keras) size (KB)</td><td>{s2["savedmodel_size_kb"]:.2f} KB (SavedModel) &nbsp;/&nbsp; {s2["keras_size_kb"]:.2f} KB (.keras)</td></tr>
  <tr><td>Compression ratio (SavedModel / TFLite &amp; .keras / TFLite)</td><td>{s2["compression_vs_savedmodel"]:.2f}&times; (vs. SavedModel) &nbsp;/&nbsp; {s2["compression_vs_keras"]:.2f}&times; (vs. .keras)</td></tr>
  <tr><td>Model test set accuracy (%)</td><td>{s1["test_accuracy"]*100:.2f}% (10,000 MNIST test images)</td></tr>
  <tr><td>Edge speedup factor (Cloud RTT mean / Edge mean)</td><td><strong>{s5["edge_speedup"]:,.1f}&times;</strong> faster than localhost cloud RTT</td></tr>
  <tr><td>Bandwidth per request (bytes)</td><td>{s5["cloud"]["payload_bytes"]:,} bytes ({s5["cloud"]["payload_bytes"]/1024:.2f} KB)</td></tr>
  <tr><td>Equivalent bandwidth at 30 FPS (KB/s)</td><td>{s5["bandwidth_30fps_kbps"]:.1f} KB/s ({s5["bandwidth_30fps_mbps"]:.2f} MB/s)</td></tr>
  <tr><td>Edge prediction matches cloud prediction?</td><td><strong>{"Yes" if s5["predictions_match"] else "No"}</strong> (both predicted digit {s5["edge"]["prediction"]}, true label {s1["test_sample_true_label"]})</td></tr>
</table>

<h3>4. Observations &amp; Inferences (Task 1)</h3>
<ul>
  <li><strong>Negligible Compute vs. Dominant Serialization/Network Tax:</strong> On the FastAPI server, actual model inference took only <strong>{s5["cloud"]["server_mean_ms"]:.3f} ms</strong>, meaning <strong>{(s4["net_overhead_mean_ms"]/s4["rtt_mean_ms"])*100:.1f}%</strong> of cloud RTT ({s4["net_overhead_mean_ms"]:.3f} ms out of {s4["rtt_mean_ms"]:.3f} ms in Step 4) came solely from JSON serialization, TCP/HTTP stack handling, and Pydantic parsing—even on loopback with 0 ms physical propagation delay.</li>
  <li><strong>Payload Inflation from JSON:</strong> Serializing 784 FP32 pixel values (3,136 raw binary bytes) into JSON text expanded the request to <strong>{s5["cloud"]["payload_bytes"]:,} bytes</strong> (1.81&times; raw tensor size). For high-resolution sensors (e.g., 1080p RGB), JSON serialization is completely untenable.</li>
  <li><strong>Quantization Without Accuracy Loss:</strong> Dynamic-range INT8 quantization reduced the SavedModel footprint by <strong>{s2["compression_vs_savedmodel"]:.2f}&times;</strong> (and the <code>.keras</code> archive by <strong>{s2["compression_vs_keras"]:.2f}&times;</strong>) down to 54.32 KB while preserving full test-set classification accuracy.</li>
</ul>

<h2>Section 6: Reflection Questions (R1–R5)</h2>

<div class="qa-card">
  <h4>R1 — Latency and Real-Time Constraints</h4>
  <p>
    <strong>Factory Line (600 parts/min &rarr; 100 ms cycle budget):</strong> Measured edge mean latency is <strong>{s5["edge"]["mean_ms"]:.3f} ms</strong> (p95: {s5["edge"]["p95_ms"]:.3f} ms), easily satisfying the 100 ms budget with &gt;99.9% timing headroom. While our localhost cloud simulation achieved {s5["cloud"]["rtt_mean_ms"]:.3f} ms mean RTT (because client and server shared the same host), adding real WAN propagation and queuing (e.g., the 350 ms cloud cycle time in Section 1) exceeds 100 ms by 3.5&times;, causing parts to pass uninspected.
  </p>
  <p>
    <strong>Autonomous Vehicle Pedestrian Detection (&lt; 10 ms budget):</strong> Even on localhost with zero network distance, our cloud RTT reached <strong>{s5["cloud"]["rtt_mean_ms"]:.3f} ms</strong> mean (<strong>{s5["cloud"]["rtt_p95_ms"]:.3f} ms</strong> p95, max {s5["cloud"]["rtt_max_ms"]:.3f} ms)—already violating the 10 ms hard deadline by over 56%. Over cellular 4G/5G WAN links (20–100+ ms RTT plus jitter/dead zones), cloud-dependent braking/perception is physically unsafe. Safety-critical ADAS perception must execute locally on embedded automotive edge accelerators.
  </p>
</div>

<div class="qa-card">
  <h4>R2 — Privacy and Data Sovereignty</h4>
  <p>Three real-world domains where streaming raw sensor inputs to the cloud creates severe compliance risks:</p>
  <ul>
    <li><strong>Bedside Clinical Monitoring &amp; Wearable Diagnostics (HIPAA):</strong> Raw patient video, ECG, or diagnostic images constitute Protected Health Information (PHI). On-device TFLite inference processes raw frames locally in volatile RAM and transmits only de-identified event alerts, eliminating continuous PHI transmission and third-party cloud exposure.</li>
    <li><strong>Smart Home Cameras &amp; Voice Assistants (GDPR Article 25 — Data Protection by Design and by Default):</strong> Always-on home audio/video captures intimate domestic life and bystanders without consent. Edge inference enforces data minimization architecturally: raw audio/video never leaves the home gateway unless a wake-word or verified intrusion event triggers locally.</li>
    <li><strong>Public Retail Analytics &amp; Biometric Access Terminals (PDPA / India DPDP Act):</strong> Uploading raw facial frames creates persistent biometric tracking databases vulnerable to breaches. Performing detection/verification directly on the terminal NPU and discarding raw pixel buffers immediately prevents unauthorized biometric retention.</li>
  </ul>
</div>

<div class="qa-card">
  <h4>R3 — Bandwidth Economics (500 Smart-City CCTV Cameras @ 25 FPS)</h4>
  <p>
    Assuming 50 KB per H.264 keyframe at 25 FPS across 500 cameras:
  </p>
  <ul>
    <li><strong>Cloud-Only Uplink:</strong> 500 &times; 25 &times; 50 KB/s = <strong>{cloud_kbps:,.0f} KB/s</strong> = <strong>{cloud_mbps_bytes:,.2f} MB/s</strong> (&approx; <strong>{cloud_gbps_dec:.2f} Gbps</strong> decimal / <strong>{cloud_gbps_bin:.2f} Gbps</strong> binary KiB continuous uplink traffic).</li>
    <li><strong>Edge AI (1-byte class label/frame):</strong> 500 &times; 25 &times; 1 B/s = 12,500 B/s = <strong>{edge_kbps:.2f} KB/s</strong> (&approx; 0.10 Mbps).</li>
    <li><strong>Savings &amp; Economics:</strong> Edge inference reduces uplink bandwidth by <strong>{bw_savings_pct:.5f}%</strong> (a <strong>{bw_reduction_x:,.0f}&times;</strong> reduction). This eliminates dedicated multi-gigabit municipal fiber upgrades, avoids massive cloud ingress/storage fees, and replaces expensive centralized GPU clusters with low-power camera SoCs/NPUs.</li>
  </ul>
</div>

<div class="qa-card">
  <h4>R4 — Connectivity and Resilience</h4>
  <p>
    When the FastAPI cloud server is unreachable (stopped or timed out), <code>cloud_client.py</code> fails immediately with a connection error, whereas <code>local_inference.py</code> executes seamlessly in <strong>{s3["mean_ms"]:.3f} ms</strong> with zero network connectivity. As verified in Extension D, a hybrid client with local fallback transitions cleanly to <code>local_fallback</code> (computing digit <strong>{ext_d["server_down"]["prediction"]}</strong> in {ext_d["server_down"]["local_compute_ms"]:.3f} ms). Three environments where offline operation is non-negotiable:
  </p>
  <ul>
    <li><strong>Underground Mines, Subsea Tunnels, and Submarines:</strong> Rock and water attenuate RF signals completely, making continuous cloud connectivity physically impossible.</li>
    <li><strong>Remote Maritime, Agricultural Drones, and Wildfire Sensors:</strong> Beyond cellular tower range where satellite links are intermittent, high-latency, or bandwidth-prohibitive.</li>
    <li><strong>Disaster-Response Robotics &amp; Tactical Operations:</strong> Earthquakes, storms, or RF jamming destroy terrestrial communication infrastructure right when autonomous navigation and triage are needed most.</li>
  </ul>
</div>

<div class="qa-card">
  <h4>R5 — Edge–Cloud Continuum (5-Question Framework Application)</h4>
  <table>
    <tr><th>Scenario</th><th>Recommended Tier</th><th>Primary Driver(s) &amp; Justification</th></tr>
    <tr>
      <td>(a) Always-on keyword spotting on a smart speaker</td>
      <td><span class="badge badge-edge">Edge</span></td>
      <td><strong>Privacy &amp; Bandwidth/Latency:</strong> Continuous room audio cannot stream 24/7 to the cloud; a tiny wake-word CNN/DS-CNN runs locally on a low-power DSP/MCU and only opens a cloud stream after detecting the trigger phrase.</td>
    </tr>
    <tr>
      <td>(b) Monthly batch analysis of patient outcome records</td>
      <td><span class="badge badge-cloud">Cloud</span></td>
      <td><strong>Compute Scale / Global Aggregation (No Real-Time Edge Constraint):</strong> Latency tolerance is hours/days, historical records already sit in a centralized clinical data warehouse, and large-scale cohort analytics require elastic cloud compute.</td>
    </tr>
    <tr>
      <td>(c) Industrial robot arm collision avoidance</td>
      <td><span class="badge badge-edge">Edge</span></td>
      <td><strong>Latency &amp; Connectivity:</strong> Requires deterministic sub-millisecond to single-digit ms actuation loops to prevent physical injury or hardware damage; network jitter or Wi-Fi drops cannot be tolerated.</td>
    </tr>
    <tr>
      <td>(d) Real-time credit card fraud detection at a payment terminal</td>
      <td><span class="badge badge-fog">Cloud / Hybrid (Edge + Cloud)</span></td>
      <td><strong>Global State &amp; Accuracy vs. Connectivity:</strong> Primary fraud scoring runs in the <strong>Cloud / regional Fog gateway</strong> because detecting stolen cards requires cross-merchant velocity and global account history unavailable to one terminal (100–300 ms checkout latency is acceptable), paired with lightweight <strong>Edge</strong> offline EMV/risk limits if connectivity fails.</td>
    </tr>
  </table>
</div>

<div class="page-break"></div>

<h2>Section 7: Advanced Extensions (Extensions A–D)</h2>

<h3>Extension A &amp; Extension C — Full INT8 Calibration &amp; 10,000-Image FP32 vs. INT8 Comparison</h3>
<p>
  We generated three TFLite artifacts from the same trained CNN: (1) unoptimized <strong>FP32 Baseline</strong> (<code>model_fp32.tflite</code>), (2) <strong>Dynamic-Range INT8</strong> (<code>model.tflite</code>, INT8 weights / FP32 activations), and (3) <strong>Full Integer INT8</strong> (<code>model_int8.tflite</code>, weights and activations quantized to <code>uint8</code> using 200 MNIST training samples for calibration). Across 1,000 test images (Extension A), Dynamic-Range scored <strong>{ext_a["dynamic_range"]["accuracy_1000"]*100:.2f}%</strong> vs. Full INT8 <strong>{ext_a["full_int8"]["accuracy_1000"]*100:.2f}%</strong>. Across the full 10,000-image MNIST test set (Extension C):
</p>
<table>
  <tr><th>Model Variant</th><th>File Size</th><th>Mean Edge Latency</th><th>p95 Latency</th><th>10,000-Image Top-1 Accuracy</th></tr>
  {ext_c_rows}
</table>
<p>
  <strong>Threshold Analysis:</strong> Full INT8 compressed the model by <strong>{ext_c[0]["size_kb"]/ext_c[2]["size_kb"]:.2f}&times;</strong> vs. FP32 with <strong>0.00%</strong> accuracy drop (97.61% vs. 97.61%), and Dynamic INT8 achieved 97.64% (+0.03%). On desktop x86 CPU with XNNPACK, Full INT8 added tiny quantize/dequantize overhead ({full_vs_fp32_ms:+.3f} ms vs. FP32, {full_vs_dyn_ms:+.3f} ms vs. Dynamic INT8), whereas on microcontrollers or Edge TPUs without floating-point units, Full INT8 enables integer-only execution. In safety/medical diagnostics, an accuracy drop &gt;0.5–1.0% (or any drop in recall for critical classes) would require Quantization-Aware Training (QAT) or keeping sensitive layers in FP16/FP32.
</p>

<h3>Extension B — Concurrent Cloud Requests (<code>asyncio</code> + <code>httpx</code>)</h3>
<table>
  <tr><th>Concurrency</th><th>Total Requests</th><th>Mean RTT</th><th>Median RTT</th><th>p95 RTT</th><th>Aggregate Throughput</th></tr>
  {ext_b_rows}
</table>
<p>
  <strong>Scalability Finding:</strong> Even with persistent HTTP keep-alive connections (faster than non-pooled <code>requests.post</code>), moving from 1 to 8 concurrent cameras caused per-request mean RTT to rise <strong>{ext_b[2]["per_req_mean_ms"]/ext_b[0]["per_req_mean_ms"]:.1f}&times;</strong> ({ext_b[0]["per_req_mean_ms"]:.3f} ms &rarr; {ext_b[2]["per_req_mean_ms"]:.3f} ms) while aggregate throughput degraded from <strong>{ext_b[0]["total_throughput_req_s"]:.1f} req/s</strong> to <strong>{ext_b[2]["total_throughput_req_s"]:.1f} req/s</strong> due to single-process uvicorn queuing, JSON deserialization overhead, and Python GIL contention. Edge AI scales horizontally by default because every camera carries its own compute.
</p>

<h3>Extension D — Connectivity Failure &amp; Graceful Local Fallback</h3>
<p>
  Testing <code>ResilientEdgeCloudClient</code> confirmed seamless fallback: when the FastAPI server was reachable, inference completed via <code>{ext_d["server_up"]["mode"]}</code> in <strong>{ext_d["server_up"]["total_latency_ms"]:.3f} ms</strong> (prediction: {ext_d["server_up"]["prediction"]}). When pointed at an unreachable endpoint, after {ext_d["server_down"]["attempts"]} bounded timeout retries ({ext_d["server_down"]["total_latency_ms"]:.1f} ms fail-fast detection), the client degraded gracefully to <code>{ext_d["server_down"]["mode"]}</code>, returning the exact same prediction (<strong>{ext_d["server_down"]["prediction"]}</strong>, confidence {ext_d["server_down"]["confidence"]:.4f}) in just <strong>{ext_d["server_down"]["local_compute_ms"]:.3f} ms</strong> of local compute.
</p>

<div class="figure-card avoid-break">
  <h4>Figure 1.6: Extensions B &amp; C Visual Benchmarks and Terminal Execution Summary</h4>
  <img src="results/ext_c_fp32_vs_int8.png" alt="Extension C Chart" class="shot" />
  <img src="results/fig4_ext_b_concurrency.png" alt="Extension B Chart" class="shot" />
  <img src="screenshots/task1/extensions_output.png" alt="Extensions Output" class="term" />
</div>

<div class="page-break"></div>

<h2>Task 2: Edge Impulse Activity — Magic Wand Gesture Recognition</h2>
<p>
  This activity applies the same Edge AI lifecycle (Data Acquisition &rarr; Feature Extraction &rarr; Neural Network Training &rarr; <code>.tflite</code> Export &amp; Netron Inspection &rarr; Cloud &amp; On-Device Mobile Inference) to 3-axis accelerometer gesture recognition in Edge Impulse project <strong><code>MagicWand-Lab1</code></strong> (ID: <code>1197388</code>) across four classes:
  <strong>Class 1: <code>idle</code></strong>, <strong>Class 2: <code>up-down</code></strong>, <strong>Class 3: <code>left-right</code></strong>, and <strong>Class 4: <code>circle</code></strong> — <strong>80 labeled time-series samples</strong> (13m 1s total at 62.5 Hz; 64 Training / 16 Test, 81%/19% split).
</p>

<table>
  <tr><th>Parameter / Metric</th><th>Quantized (<code>int8</code>)</th><th>Unoptimized (<code>float32</code>)</th></tr>
  <tr><td>Dataset Split (80 samples, 62.5 Hz)</td><td colspan="2">64 Training (10m 33s; 2,149 windows) &nbsp;/&nbsp; 16 Test (2m 28s; 610 windows)</td></tr>
  <tr><td>Impulse Pipeline (<code>2,000 ms</code> / <code>200 ms</code> stride)</td><td colspan="2">Spectral Analysis (FFT 16, log spectrum, 39 features) &rarr; Dense(20) &rarr; Dense(10) &rarr; Softmax(4)</td></tr>
  <tr><td>Validation Accuracy / Loss (30 epochs, lr=0.0005)</td><td><strong>99.3%</strong> / 0.02 (F1: 0.99)</td><td><strong>99.8%</strong> / 0.02 (F1: 1.00)</td></tr>
  <tr><td>Cloud Model Testing Accuracy (16 samples / 610 windows)</td><td>Disabled in Studio dropdown</td><td><strong>100.00%</strong> (AUC 1.00, 0 misclassifications)</td></tr>
  <tr><td>Exported <code>.tflite</code> Model File Size</td><td><strong>3,528 bytes</strong> (3.45 KB)</td><td><strong>6,196 bytes</strong> (6.05 KB)</td></tr>
  <tr><td>EON Compiler Profile (Cortex-M4F 80 MHz)</td><td>1 ms, 1.4 KB RAM, 15.2 KB Flash</td><td>1 ms, 1.5 KB RAM, 14.8 KB Flash</td></tr>
  <tr><td>DSP (Spectral Features) On-Device Profile</td><td colspan="2">13 ms processing time, 2 KB peak RAM</td></tr>
  <tr><td>Input / Output Tensors (verified in Netron &amp; TFLite)</td><td><code>int8[1,39]</code> &rarr; <code>int8[1,4]</code></td><td><code>float32[1,39]</code> &rarr; <code>float32[1,4]</code></td></tr>
</table>

<div class="highlight-box">
  <strong>Task 2 Observations:</strong> Using a <code>2,000 ms</code> sliding window with <code>200 ms</code> stride (instead of the initial <code>10,000 ms</code> window) handled the shorter 4s–7s samples cleanly and expanded 64 training recordings into 2,149 training windows, producing four clearly separated spectral clusters. Full <code>int8</code> quantization shrank the classifier by <strong>1.76&times;</strong> (6,196 B &rarr; 3,528 B) with only a 0.5% validation accuracy trade-off (99.8% &rarr; 99.3%) and 1 ms profiled inference latency. Finally, offline mobile deployment (<code>smartphone.edgeimpulse.com</code>, WebAssembly) accurately classified all four gestures with zero internet connectivity: <code>idle</code> (0.83), <code>circle</code> (0.99), <code>up-down</code> (0.78), and <code>left-right</code> (0.98).
</div>

{task2_html}

<h2>Conclusions</h2>
<ul>
  <li><strong>Latency &amp; Determinism:</strong> On-device TFLite inference ({s5["edge"]["mean_ms"]:.3f} ms mean, {s5["edge"]["p95_ms"]:.3f} ms p95) outperformed even a localhost FastAPI REST service ({s5["cloud"]["rtt_mean_ms"]:.3f} ms mean) by <strong>{s5["edge_speedup"]:,.1f}&times;</strong>, proving that serialization and network overhead dominate total response time.</li>
  <li><strong>Footprint &amp; Accuracy:</strong> Dynamic-range and full INT8 quantization achieved ~<strong>4.2&times;</strong> compression vs. SavedModel ({s2["savedmodel_size_kb"]:.1f} KB &rarr; {s2["tflite_size_kb"]:.1f} KB) with zero degradation in 10,000-image MNIST accuracy (97.61% FP32 vs. 97.64% Dynamic INT8 vs. 97.61% Full INT8).</li>
  <li><strong>Bandwidth, Privacy &amp; Resilience:</strong> Edge inference eliminates raw pixel transmission (saving 167 KB/s at 30 FPS for MNIST and 99.998% uplink traffic for 500 smart-city cameras), enforces privacy-by-design compliance, and maintains 100% uptime under network failures via local fallback.</li>
</ul>

<h2>References</h2>
<ol>
  <li>Situnayake, D., &amp; Plunkett, J. (2023). <em>AI at the Edge</em>. O'Reilly Media. Chapters 1 &amp; 3.</li>
  <li>Shi, W., Cao, J., Zhang, Q., Li, Y., &amp; Xu, L. (2016). Edge Computing: Vision and Challenges. <em>IEEE IoT Journal</em>, 3(5), 637–646.</li>
  <li>Google TensorFlow Lite Documentation: <a href="https://www.tensorflow.org/lite/guide">https://www.tensorflow.org/lite/guide</a></li>
  <li>FastAPI Documentation: <a href="https://fastapi.tiangolo.com/">https://fastapi.tiangolo.com/</a></li>
  <li>Edge Impulse Documentation &amp; Netron Model Visualizer: <a href="https://netron.app/">https://netron.app/</a></li>
</ol>

</body>
</html>
"""

    with open("Lab1_Report.html", "w", encoding="utf-8") as f:
        f.write(page_html)
    print("[OK] Generated Lab1_Report.html")


def export_pdf():
    edge_paths = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ]
    browser = next((p for p in edge_paths if os.path.exists(p)), None)
    if not browser:
        raise FileNotFoundError("Microsoft Edge / Chrome not found for PDF export.")

    html_abs = os.path.abspath("Lab1_Report.html").replace("\\", "/")
    pdf_abs = os.path.abspath("Lab1_Report.pdf")
    user_data_dir = os.path.abspath("../.edge_pdf_profile")
    os.makedirs(user_data_dir, exist_ok=True)

    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        f"--user-data-dir={user_data_dir}",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_abs}",
        f"file:///{html_abs}",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0 or not os.path.exists(pdf_abs):
        # Fallback without =new
        cmd[1] = "--headless"
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if proc.returncode != 0 or not os.path.exists(pdf_abs):
            raise RuntimeError(f"PDF export failed: {proc.stderr}")
    print(f"[OK] Generated Lab1_Report.pdf ({os.path.getsize(pdf_abs)/1024:.1f} KB)")


if __name__ == "__main__":
    build_html()
    export_pdf()
