import time

import torch

from common import GPUMemorySnapshot, TransformersModel, MODEL_NAME

PROMPT_LENGTHS = [16, 128, 512, 1024]
OUTPUT_TOKENS = 128
NUM_RUNS = 5

_BASE_TEXT = (
    "Large language model inference involves "
    "processing input tokens and generating output tokens. "
) * 500


def main():
    bench = TransformersModel(model_name=MODEL_NAME, max_new_tokens=OUTPUT_TOKENS)

    all_tokens = bench.tokenizer(_BASE_TEXT, return_tensors="pt")["input_ids"]

    results = []

    for prompt_length in PROMPT_LENGTHS:
        input_ids = all_tokens[:, :prompt_length].to("cuda")
        inputs = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}

        bench.warmup(inputs)
        GPUMemorySnapshot.reset_and_capture()

        latencies: list[float] = []

        for _ in range(NUM_RUNS):
            torch.cuda.synchronize()
            start = time.perf_counter()

            output = bench.generate(inputs)

            torch.cuda.synchronize()
            latencies.append(time.perf_counter() - start)

        avg_latency = sum(latencies) / NUM_RUNS
        generated = output.shape[1] - prompt_length
        mem = GPUMemorySnapshot.capture()

        results.append(
            {
                "prompt_tokens": prompt_length,
                "output_tokens": generated,
                "latency": avg_latency,
                "throughput": generated / avg_latency,
                "peak_memory_gb": mem.allocated_gb,
            }
        )

    print("\n========== PROMPT LENGTH BENCHMARK ==========")
    print(
        f"{'Input':>10} {'Output':>10} {'Latency':>12} {'Tokens/sec':>12} {'GPU GB':>10}"
    )
    for r in results:
        print(
            f"{r['prompt_tokens']:>10} "
            f"{r['output_tokens']:>10} "
            f"{r['latency']:>11.3f}s "
            f"{r['throughput']:>12.2f} "
            f"{r['peak_memory_gb']:>10.2f}"
        )


if __name__ == "__main__":
    main()
