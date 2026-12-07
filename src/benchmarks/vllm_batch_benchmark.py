import statistics
import time
from datetime import datetime, timezone

import torch
import vllm
from vllm import LLM, SamplingParams

from common import MODEL_NAME, percentile, save_json

PROMPT = """
Explain how continuous batching improves throughput
in large language model inference.
"""

OUTPUT_TOKENS = 128
BATCH_SIZES = [1, 2, 4, 8]
NUM_RUNS = 5


def main():
    print(f"Loading model: {MODEL_NAME}")

    llm = LLM(
        model=MODEL_NAME,
        dtype="half",
        max_model_len=2048,
        max_num_seqs=8,
        gpu_memory_utilization=0.55,
        enforce_eager=True,
        enable_prefix_caching=False,
    )

    sampling_params = SamplingParams(max_tokens=OUTPUT_TOKENS, temperature=0.0)

    print("Warming up model...")
    llm.generate([PROMPT], sampling_params)
    torch.cuda.synchronize()

    all_results = []

    print("\nStarting vLLM batch benchmarks...\n")

    for batch_size in BATCH_SIZES:
        prompts = [PROMPT] * batch_size
        latencies: list[float] = []
        total_generated = 0

        print(f"Testing batch size: {batch_size}")

        for _ in range(NUM_RUNS):
            torch.cuda.synchronize()
            start = time.perf_counter()

            outputs = llm.generate(prompts, sampling_params)

            torch.cuda.synchronize()
            latencies.append(time.perf_counter() - start)
            total_generated += sum(len(o.outputs[0].token_ids) for o in outputs)

        avg_latency = statistics.mean(latencies)
        throughput = total_generated / sum(latencies)

        result = {
            "batch_size": batch_size,
            "num_runs": NUM_RUNS,
            "average_batch_latency_seconds": avg_latency,
            "p95_batch_latency_seconds": percentile(latencies, 95),
            "aggregate_throughput_tokens_per_second": throughput,
            "average_requests_per_second": batch_size / avg_latency,
            "average_generated_tokens_per_request": total_generated
            / (NUM_RUNS * batch_size),
        }
        all_results.append(result)

        print(f"  Avg batch latency: {avg_latency:.3f}s")
        print(f"  P95 batch latency: {result['p95_batch_latency_seconds']:.3f}s")
        print(f"  Aggregate throughput: {throughput:.2f} tokens/sec\n")

    save_json(
        {
            "experiment": "vllm_batch_inference",
            "model": MODEL_NAME,
            "gpu": torch.cuda.get_device_name(0),
            "precision": "FP16",
            "vllm_version": vllm.__version__,
            "output_tokens_requested": OUTPUT_TOKENS,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "results": all_results,
        },
        "vllm_batch_benchmark.json",
    )

    print("\n========== vLLM BATCH BENCHMARK ==========")
    print(
        f"{'Batch Size':>12} {'Avg Latency':>14} {'P95 Latency':>14} {'Throughput':>14}"
    )
    for r in all_results:
        print(
            f"{r['batch_size']:>12} "
            f"{r['average_batch_latency_seconds']:>13.3f}s "
            f"{r['p95_batch_latency_seconds']:>13.3f}s "
            f"{r['aggregate_throughput_tokens_per_second']:>13.2f}"
        )


if __name__ == "__main__":
    main()
