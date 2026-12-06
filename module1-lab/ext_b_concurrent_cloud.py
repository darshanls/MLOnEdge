"""
ext_b_concurrent_cloud.py
Lab 1 — Extension B: Concurrent Cloud Requests using asyncio + httpx.
Simulates 4 (and 8, 16) cameras hitting the FastAPI endpoint simultaneously
vs sequential single-request baseline.
"""
import os
import time
import json
import asyncio
import numpy as np
import httpx

URL = os.environ.get("CLOUD_INFER_URL", "http://127.0.0.1:8000/infer")


async def timed_post(client: httpx.AsyncClient, payload: dict) -> float:
    t0 = time.perf_counter()
    resp = await client.post(URL, json=payload, timeout=15.0)
    resp.raise_for_status()
    return (time.perf_counter() - t0) * 1000.0


async def run_sequential(client: httpx.AsyncClient, payload: dict, total_requests: int):
    # Warm-up
    await timed_post(client, payload)
    latencies = []
    t_start = time.perf_counter()
    for _ in range(total_requests):
        latencies.append(await timed_post(client, payload))
    wall_sec = time.perf_counter() - t_start
    arr = np.array(latencies)
    return {
        "concurrency": 1,
        "total_requests": total_requests,
        "wall_time_sec": float(wall_sec),
        "per_req_mean_ms": float(arr.mean()),
        "per_req_median_ms": float(np.median(arr)),
        "per_req_p95_ms": float(np.percentile(arr, 95)),
        "total_throughput_req_s": float(total_requests / wall_sec),
    }


async def run_concurrent(
    client: httpx.AsyncClient, payload: dict, concurrency: int, batches: int = 25
):
    total_requests = concurrency * batches
    # Warm-up
    await asyncio.gather(*[timed_post(client, payload) for _ in range(concurrency)])

    latencies = []
    t_start = time.perf_counter()
    for _ in range(batches):
        batch_times = await asyncio.gather(
            *[timed_post(client, payload) for _ in range(concurrency)]
        )
        latencies.extend(batch_times)
    wall_sec = time.perf_counter() - t_start
    arr = np.array(latencies)
    return {
        "concurrency": concurrency,
        "total_requests": total_requests,
        "wall_time_sec": float(wall_sec),
        "per_req_mean_ms": float(arr.mean()),
        "per_req_median_ms": float(np.median(arr)),
        "per_req_p95_ms": float(np.percentile(arr, 95)),
        "total_throughput_req_s": float(total_requests / wall_sec),
    }


async def main_async():
    x = (
        np.load("test_sample.npy")
        if os.path.exists("test_sample.npy")
        else np.random.rand(1, 28, 28, 1).astype(np.float32)
    )
    payload = {"data": x.flatten().tolist()}

    async with httpx.AsyncClient() as client:
        seq_res = await run_sequential(client, payload, total_requests=100)
        conc4_res = await run_concurrent(client, payload, concurrency=4, batches=25)
        conc8_res = await run_concurrent(client, payload, concurrency=8, batches=15)

    results = [seq_res, conc4_res, conc8_res]
    print("\n" + "=" * 72)
    print("  EXTENSION B: CONCURRENT CLOUD REQUESTS BENCHMARK (httpx + asyncio)")
    print("=" * 72)
    print(
        f'  {"Concurrency":<14} {"Requests":>10} {"Mean RTT (ms)":>15} '
        f'{"p95 RTT (ms)":>15} {"Throughput (req/s)":>16}'
    )
    print("-" * 72)
    for r in results:
        print(
            f'  {str(r["concurrency"]) + " cam(s)":<14} {r["total_requests"]:>10} '
            f'{r["per_req_mean_ms"]:>15.3f} {r["per_req_p95_ms"]:>15.3f} '
            f'{r["total_throughput_req_s"]:>16.1f}'
        )
    print("=" * 72)

    os.makedirs("results", exist_ok=True)
    with open("results/ext_b_concurrent.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    asyncio.run(main_async())
