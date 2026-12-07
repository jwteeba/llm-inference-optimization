# Experiment 004: Transformers Independent Concurrency

## 1. Objective

Measure how Hugging Face Transformers behaves when multiple independent generation requests are launched concurrently on a single GPU.

The experiment examines aggregate output throughput, request latency, and GPU memory as concurrency increases.

## 2. Environment

| Component | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 2070 SUPER |
| GPU architecture | Turing |
| Model | Qwen/Qwen2.5-0.5B-Instruct |
| Framework | Hugging Face Transformers |
| Precision | FP16 |
| Execution device | CUDA |

## 3. Methodology

The benchmark used a Python `ThreadPoolExecutor`, a synchronization barrier to start requests together, and separate CUDA streams for the concurrent generation calls.

Each request generated 128 output tokens. Concurrency was varied from one to eight simultaneous requests.

This setup measures independent calls to `model.generate()`. It is not equivalent to a serving engine that performs coordinated continuous batching.

## 4. Results

| Concurrency | Average request latency | P95 latency | Aggregate throughput | Peak allocated GPU memory |
|---:|---:|---:|---:|---:|
| 1 | 2.252s | 2.252s | 56.79 tok/s | 0.94 GB |
| 2 | 4.086s | 4.100s | 62.39 tok/s | 0.96 GB |
| 4 | 8.960s | 8.980s | 56.97 tok/s | 1.00 GB |
| 8 | 19.336s | 19.362s | 52.88 tok/s | 1.07 GB |

## 5. Analysis

Increasing the number of independent generation calls did not produce a corresponding increase in aggregate throughput. Throughput peaked at concurrency two and then declined, while average request latency increased substantially.

At concurrency eight, average request latency reached approximately 19.34 seconds, compared with 2.25 seconds for a single request.

This indicates that launching independent generation loops through threads and CUDA streams did not provide efficient batching for this workload. The results motivate evaluating an inference engine designed to schedule and batch multiple requests.

## 6. Limitations

- CUDA streams do not guarantee useful overlap or coordinated batching.
- This benchmark is not a direct comparison with vLLM's scheduler.
- Results depend on the implementation, synchronization, GPU, and workload.
- The benchmark measures end-to-end request latency and aggregate throughput, not concurrent per-request TTFT or ITL.

## 7. Conclusion

Independent concurrent calls to Transformers provided limited aggregate throughput improvement and substantially increased request latency at higher concurrency. This experiment establishes motivation for testing inference engines with integrated request scheduling and batching.
