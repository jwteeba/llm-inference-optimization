import time

import torch

from common import GPUMemorySnapshot, TransformersModel, MODEL_NAME

PROMPT = """
Explain how continuous batching improves throughput
in large language model inference.
"""

MAX_NEW_TOKENS = 128
NUM_RUNS = 5


def main():
    bench = TransformersModel(model_name=MODEL_NAME, max_new_tokens=MAX_NEW_TOKENS)
    inputs = bench.tokenize(PROMPT)
    input_tokens = inputs["input_ids"].shape[1]

    bench.warmup(inputs)
    GPUMemorySnapshot.reset_and_capture()

    latencies: list[float] = []
    generated_tokens: list[int] = []

    for run in range(NUM_RUNS):
        torch.cuda.synchronize()
        start = time.perf_counter()

        output = bench.generate(inputs)

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        n_generated = output.shape[1] - input_tokens
        latencies.append(elapsed)
        generated_tokens.append(n_generated)
        print(f"Run {run + 1}: {elapsed:.3f}s | {n_generated} generated tokens")

    avg_latency = sum(latencies) / NUM_RUNS
    avg_tokens = sum(generated_tokens) / NUM_RUNS
    mem = GPUMemorySnapshot.capture()

    print("\n========== BASELINE RESULTS ==========")
    print(f"Model:                    {MODEL_NAME}")
    print(f"GPU:                      {torch.cuda.get_device_name(0)}")
    print(f"Input tokens:             {input_tokens}")
    print(f"Avg generated tokens:     {avg_tokens:.1f}")
    print(f"Avg generation latency:   {avg_latency:.3f}s")
    print(f"Generation throughput:    {avg_tokens / avg_latency:.2f} tokens/sec")
    print(f"Peak GPU allocated:       {mem.allocated_gb:.2f} GB")
    print(f"Peak GPU reserved:        {mem.reserved_gb:.2f} GB")


if __name__ == "__main__":
    main()
