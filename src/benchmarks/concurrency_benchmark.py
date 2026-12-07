import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone

import torch

from common import (
    GPUMemorySnapshot,
    TransformersModel,
    MODEL_NAME,
    percentile,
    save_json,
)

PROMPT = """
Explain how continuous batching improves throughput
in large language model inference.
"""

OUTPUT_TOKENS = 128
CONCURRENCY_LEVELS = [1, 2, 4, 8]


@dataclass
class RequestResult:
    latency: float
    generated_tokens: int


def _run_request(
    bench: TransformersModel,
    inputs: dict,
    barrier: threading.Barrier,
) -> RequestResult:
    """
    Execute one inference request on a dedicated CUDA stream.
    The barrier ensures all workers start their GPU work simultaneously.
    """
    stream = torch.cuda.Stream()
    barrier.wait()
    start = time.perf_counter()

    with torch.cuda.stream(stream):
        output = bench.generate(inputs)

    stream.synchronize()
    elapsed = time.perf_counter() - start

    return RequestResult(
        latency=elapsed,
        generated_tokens=output.shape[1] - inputs["input_ids"].shape[1],
    )


def benchmark_concurrency(
    bench: TransformersModel,
    inputs: dict,
    concurrency: int,
) -> dict:
    barrier = threading.Barrier(concurrency)

    torch.cuda.synchronize()
    GPUMemorySnapshot.reset_and_capture()

    batch_start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [
            executor.submit(_run_request, bench, inputs, barrier)
            for _ in range(concurrency)
        ]
        results = [f.result() for f in futures]

    torch.cuda.synchronize()
    batch_duration = time.perf_counter() - batch_start

    latencies = [r.latency for r in results]
    total_tokens = sum(r.generated_tokens for r in results)
    mem = GPUMemorySnapshot.capture()

    return {
        "concurrency": concurrency,
        "requests": len(results),
        "total_tokens": total_tokens,
        "batch_duration_seconds": batch_duration,
        "average_latency_seconds": statistics.mean(latencies),
        "p95_latency_seconds": percentile(latencies, 95),
        "throughput_tokens_per_second": total_tokens / batch_duration,
        "peak_gpu_allocated_gb": mem.allocated_gb,
        "peak_gpu_reserved_gb": mem.reserved_gb,
    }


def main():
    bench = TransformersModel(model_name=MODEL_NAME, max_new_tokens=OUTPUT_TOKENS)
    inputs = bench.tokenize(PROMPT)

    print("Warming up model...")
    bench.warmup(inputs)

    all_results = []

    print("\nStarting concurrency benchmarks...\n")

    for concurrency in CONCURRENCY_LEVELS:
        print(f"Testing concurrency: {concurrency}")
        try:
            result = benchmark_concurrency(bench, inputs, concurrency)
            all_results.append(result)
            print(f"  Avg latency:  {result['average_latency_seconds']:.3f}s")
            print(f"  P95 latency:  {result['p95_latency_seconds']:.3f}s")
            print(
                f"  Throughput:   {result['throughput_tokens_per_second']:.2f} tokens/sec"
            )
            print(f"  Peak GPU mem: {result['peak_gpu_allocated_gb']:.2f} GB\n")
        except Exception as error:
            print(f"Benchmark failed at concurrency {concurrency}: {error}")
            break

    save_json(
        {
            "experiment": "concurrent_inference",
            "model": MODEL_NAME,
            "gpu": torch.cuda.get_device_name(0),
            "precision": "FP16",
            "output_tokens_requested": OUTPUT_TOKENS,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "results": all_results,
        },
        "concurrency_benchmark.json",
    )

    print("\n========== CONCURRENCY BENCHMARK ==========")
    print(
        f"{'Requests':>10} {'Avg Latency':>14} {'P95 Latency':>14} {'Throughput':>14} {'GPU GB':>10}"
    )
    for r in all_results:
        print(
            f"{r['concurrency']:>10} "
            f"{r['average_latency_seconds']:>13.3f}s "
            f"{r['p95_latency_seconds']:>13.3f}s "
            f"{r['throughput_tokens_per_second']:>13.2f} "
            f"{r['peak_gpu_allocated_gb']:>10.2f}"
        )


if __name__ == "__main__":
    main()
