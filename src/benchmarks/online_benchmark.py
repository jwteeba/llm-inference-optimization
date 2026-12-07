import argparse
import asyncio
import json
import statistics
import subprocess
import time
from datetime import datetime, timezone

import httpx

from common import MODEL_NAME, percentile, save_json

BASE_URL = "http://127.0.0.1:8000"

PROMPT = """
Explain how continuous batching improves the throughput of an
LLM inference server. Include a practical example.
"""

_SENTINEL = object()


def gpu_memory_usage() -> dict | None:
    """Read GPU memory usage from nvidia-smi."""
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        used, total = output.strip().split(",")
        return {"used_mb": int(used.strip()), "total_mb": int(total.strip())}
    except Exception:
        return None


async def send_request(
    client: httpx.AsyncClient,
    request_id: int | str,
    max_tokens: int,
) -> dict:
    """
    Send one streaming completion request and measure:
    - TTFT: time to first non-empty text chunk
    - End-to-end latency
    - Inter-chunk latencies
    - Output token count (from the API usage field, not re-tokenization)
    """
    payload = {
        "model": MODEL_NAME,
        "prompt": PROMPT,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    start_time = time.perf_counter()
    first_token_time: float | None = None
    chunk_times: list[float] = []
    output_tokens = 0

    async with client.stream(
        "POST", f"{BASE_URL}/v1/completions", json=payload
    ) as response:
        response.raise_for_status()

        async for line in response.aiter_lines():
            if not line.startswith("data: "):
                continue

            data = line[6:]
            if data == "[DONE]":
                break

            chunk = json.loads(data)

            # Accumulate token count from the usage field when available.
            if usage := chunk.get("usage"):
                output_tokens = usage.get("completion_tokens", output_tokens)
                continue

            choices = chunk.get("choices", [])
            if not choices or not choices[0].get("text"):
                continue

            received_at = time.perf_counter()
            if first_token_time is None:
                first_token_time = received_at
            chunk_times.append(received_at)

    end_time = time.perf_counter()
    latency = end_time - start_time

    ttft = (first_token_time - start_time) if first_token_time is not None else None
    generation_duration = (
        (end_time - first_token_time) if first_token_time is not None else None
    )

    inter_chunk = [
        chunk_times[i] - chunk_times[i - 1] for i in range(1, len(chunk_times))
    ]

    return {
        "request_id": request_id,
        "latency_seconds": latency,
        "ttft_seconds": ttft,
        "generation_duration_seconds": generation_duration,
        "output_tokens": output_tokens,
        "output_tokens_per_second": (
            output_tokens / generation_duration
            if generation_duration and generation_duration > 0
            else None
        ),
        "inter_chunk_latency_avg_seconds": (
            statistics.mean(inter_chunk) if inter_chunk else None
        ),
        "inter_chunk_latency_p95_seconds": (
            percentile(inter_chunk, 95) if inter_chunk else None
        ),
        "received_chunks": len(chunk_times),
    }


async def run_concurrency_test(
    concurrency: int,
    total_requests: int,
    max_tokens: int,
) -> dict:
    """Closed-loop benchmark: each worker submits its next request after the previous completes."""
    print(f"\nRunning concurrency={concurrency}, requests={total_requests}")

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(180.0, connect=10.0),
        limits=httpx.Limits(
            max_connections=concurrency + 2,
            max_keepalive_connections=concurrency + 2,
        ),
    ) as client:
        # Warmup: excluded from measurements.
        await send_request(client, "warmup", max_tokens=32)

        queue: asyncio.Queue = asyncio.Queue()
        for request_id in range(total_requests):
            queue.put_nowait(request_id)

        results: list[dict] = []

        async def worker() -> None:
            while not queue.empty():
                try:
                    request_id = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                try:
                    result = await send_request(client, request_id, max_tokens)
                    results.append(result)
                finally:
                    queue.task_done()

        start_time = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        elapsed = time.perf_counter() - start_time

    if not results:
        raise RuntimeError("No benchmark requests completed.")

    latencies = [r["latency_seconds"] for r in results]
    ttfts = [r["ttft_seconds"] for r in results if r["ttft_seconds"] is not None]
    chunk_lats = [
        r["inter_chunk_latency_avg_seconds"]
        for r in results
        if r["inter_chunk_latency_avg_seconds"] is not None
    ]
    total_output_tokens = sum(r["output_tokens"] for r in results)

    summary = {
        "concurrency": concurrency,
        "completed_requests": len(results),
        "test_duration_seconds": elapsed,
        "requests_per_second": len(results) / elapsed,
        "aggregate_output_tokens_per_second": total_output_tokens / elapsed,
        "total_output_tokens": total_output_tokens,
        "request_latency": {
            "p50_seconds": percentile(latencies, 50),
            "p95_seconds": percentile(latencies, 95),
            "p99_seconds": percentile(latencies, 99),
            "average_seconds": statistics.mean(latencies),
        },
        "ttft": {
            "p50_seconds": percentile(ttfts, 50) if ttfts else None,
            "p95_seconds": percentile(ttfts, 95) if ttfts else None,
            "average_seconds": statistics.mean(ttfts) if ttfts else None,
        },
        "inter_chunk_latency": {
            "average_seconds": statistics.mean(chunk_lats) if chunk_lats else None,
            "p95_seconds": percentile(chunk_lats, 95) if chunk_lats else None,
        },
        "individual_requests": results,
    }

    print(
        f"  Completed:      {len(results)}\n"
        f"  Duration:       {elapsed:.2f}s\n"
        f"  Req/sec:        {summary['requests_per_second']:.2f}\n"
        f"  Tok/sec:        {summary['aggregate_output_tokens_per_second']:.2f}\n"
        f"  P50 latency:    {summary['request_latency']['p50_seconds']:.3f}s\n"
        f"  P95 latency:    {summary['request_latency']['p95_seconds']:.3f}s\n"
        f"  P50 TTFT:       {summary['ttft']['p50_seconds']:.3f}s"
    )

    return summary


async def main(args: argparse.Namespace) -> None:
    results = {
        "experiment": "006_online_vllm_benchmark",
        "model": MODEL_NAME,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "server": BASE_URL,
        "max_output_tokens": args.max_tokens,
        "requests_per_concurrency_level": args.requests,
        "methodology": (
            "Closed-loop workload: each worker submits its next "
            "request after its previous request completes."
        ),
        "gpu_memory_before": gpu_memory_usage(),
        "concurrency_results": [],
    }

    for concurrency in args.concurrency:
        summary = await run_concurrency_test(
            concurrency=concurrency,
            total_requests=args.requests,
            max_tokens=args.max_tokens,
        )
        results["concurrency_results"].append(summary)

    results["gpu_memory_after"] = gpu_memory_usage()

    save_json(results, "online_benchmark.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument(
        "--requests", type=int, default=30, help="Total requests per concurrency level."
    )
    parser.add_argument("--max-tokens", type=int, default=128)

    asyncio.run(main(parser.parse_args()))
