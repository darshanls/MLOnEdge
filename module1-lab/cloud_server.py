"""
cloud_server.py
Lab 1 — Step 4a: FastAPI server simulating a cloud inference API.
Run this FIRST in Terminal 1, then run cloud_client.py in Terminal 2.
"""
import time
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        from tensorflow.lite.python.interpreter import Interpreter

app = FastAPI(title="Lab1 Cloud Inference")

# Load model once at server startup
interpreter = Interpreter(model_path="model.tflite")
interpreter.allocate_tensors()
inp = interpreter.get_input_details()[0]
out = interpreter.get_output_details()[0]
print("[OK] Model ready on port 8000")


class InferenceRequest(BaseModel):
    data: list  # 784 float values (1x28x28x1 flattened)


@app.get("/")
def health():
    return {"status": "healthy"}


@app.post("/infer")
@app.post("/predict")
def infer(req: InferenceRequest):
    try:
        x = np.array(req.data, dtype=np.float32).reshape(1, 28, 28, 1)
        t0 = time.perf_counter()
        interpreter.set_tensor(inp["index"], x)
        interpreter.invoke()
        server_ms = (time.perf_counter() - t0) * 1000.0
        output_probs = interpreter.get_tensor(out["index"])
        pred = int(np.argmax(output_probs))
        conf = float(np.max(output_probs))
        return {
            "prediction": pred,
            "confidence": round(conf, 4),
            "server_latency_ms": round(server_ms, 3),
            "payload_bytes": len(req.data) * 4,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
