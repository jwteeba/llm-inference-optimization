import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

PROMPT = """
Explain how continuous batching improves throughput
in large language model inference.
"""

MAX_NEW_TOKENS = 128
NUM_RUNS = 5


def main():
    print(f"Loading model: {MODEL_NAME}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Load model onto GPU using FP16 precision
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="cuda",
    )

    model.eval()

    print("Model loaded successfully.")

    # Tokenize input
    inputs = tokenizer(PROMPT, return_tensors="pt")
    inputs = {key: value.to("cuda") for key, value in inputs.items()}

    input_tokens = inputs["input_ids"].shape[1]

    # Warm-up run: initialize GPU execution paths
    with torch.inference_mode():
        _ = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            use_cache=True,
        )

    torch.cuda.synchronize()

    # Reset peak memory counters before measurement
    torch.cuda.reset_peak_memory_stats()

    latencies = []
    generated_tokens = []

    # Run benchmark
    for run in range(NUM_RUNS):
        torch.cuda.synchronize()
        start = time.perf_counter()

        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
            )

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        num_generated = output.shape[1] - input_tokens

        latencies.append(elapsed)
        generated_tokens.append(num_generated)

        print(
            f"Run {run + 1}: "
            f"{elapsed:.3f}s | "
            f"{num_generated} generated tokens"
        )

    # Calculate metrics
    avg_latency = sum(latencies) / len(latencies)
    avg_tokens = sum(generated_tokens) / len(generated_tokens)

    tokens_per_second = avg_tokens / avg_latency

    peak_memory = (
        torch.cuda.max_memory_allocated() / 1024**3
    )

    peak_reserved = (
        torch.cuda.max_memory_reserved() / 1024**3
    )

    print("\n========== BASELINE RESULTS ==========")
    print(f"Model: {MODEL_NAME}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Input tokens: {input_tokens}")
    print(f"Average generated tokens: {avg_tokens:.1f}")
    print(f"Average generation latency: {avg_latency:.3f}s")
    print(f"Generation throughput: {tokens_per_second:.2f} tokens/sec")
    print(f"Peak GPU memory allocated: {peak_memory:.2f} GB")
    print(f"Peak GPU memory reserved: {peak_reserved:.2f} GB")


if __name__ == "__main__":
    main()