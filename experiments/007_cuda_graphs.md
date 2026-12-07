# Experiment 007: CUDA Graphs vs. Eager Execution

## 1. Objective

Evaluate the impact of CUDA Graph execution on LLM inference performance using vLLM.

The experiment compares eager execution against CUDA Graph execution across multiple concurrency levels. The goal is to determine how CUDA Graphs affect aggregate throughput, request latency, and time to first token (TTFT).

## 2. Environment

| Component | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 2070 SUPER |
| GPU Architecture | Turing |
| GPU Memory | 8 GB |
| Model | Qwen/Qwen2.5-0.5B-Instruct |
| Inference Engine | vLLM 0.34.0 |
| Model Precision | FP16 |
| Framework | PyTorch |
| Maximum Model Length | 2,048 tokens |
| Maximum Concurrent Sequences | 8 |
| GPU Memory Utilization | 0.55 |
| Benchmark Output Length | 128 tokens |

## 3. Methodology

The experiment used vLLM's OpenAI-compatible HTTP server and a custom asynchronous Python benchmark client.

Two execution configurations were evaluated:

**Eager execution**
- Started vLLM with `--enforce-eager`.
- Disabled CUDA Graph execution.
- Used standard eager GPU operation execution.

**CUDA Graph execution**
- Started vLLM without `--enforce-eager`.
- Allowed vLLM to capture and replay CUDA Graphs.
- Verified successful graph capture during server initialization.

### Workload

| Parameter | Value |
|---|---:|
| Concurrency levels | 1, 2, 4, 8 |
| Requests per concurrency level | 30 |
| Output tokens per request | 128 |
| Warmup | One request per concurrency level |
| Repeated benchmark runs | 3 per execution mode |
| Request pattern | Closed-loop |
| Prompt | Fixed prompt across requests |

Warmup requests were excluded from the reported measurements.

Each concurrency worker submitted another request after its previous request completed. Consequently, this is a closed-loop workload rather than a fixed request-arrival-rate test.

### Metrics

- **Aggregate throughput:** Total generated output tokens divided by total benchmark duration.
- **P50 latency:** Median end-to-end request latency.
- **P95 latency:** 95th-percentile end-to-end request latency.
- **P50 TTFT:** Median time from request submission until the first nonempty streamed text chunk.

TTFT is measured at the HTTP client using streamed text chunks, not GPU-level token timestamps.

## 4. Results

The following values represent averages across three benchmark runs for each execution mode.

### Aggregate Throughput

| Concurrency | Eager (tok/s) | CUDA Graphs (tok/s) | Improvement |
|---:|---:|---:|---:|
| 1 | 65.18 | 282.50 | 4.33× |
| 2 | 127.35 | 536.32 | 4.21× |
| 4 | 238.84 | 986.10 | 4.13× |
| 8 | 466.81 | 1,853.90 | 3.97× |

### Request Latency

| Concurrency | Eager P50 | CUDA Graph P50 | Eager P95 | CUDA Graph P95 |
|---:|---:|---:|---:|---:|
| 1 | 1.959s | 0.449s | 2.051s | 0.471s |
| 2 | 2.008s | 0.475s | 2.090s | 0.489s |
| 4 | 2.003s | 0.488s | 2.067s | 0.498s |
| 8 | 2.036s | 0.518s | 2.113s | 0.531s |

### Time to First Token

| Concurrency | Eager TTFT | CUDA Graph TTFT |
|---:|---:|---:|
| 1 | 36.3ms | 20.0ms |
| 2 | 43.7ms | 32.7ms |
| 4 | 55.7ms | 32.0ms |
| 8 | 60.3ms | 35.7ms |

### Throughput Improvement

At concurrency 8, CUDA Graph execution increased aggregate throughput from 466.81 to 1,853.90 tokens/sec.

This represents approximately a **3.97× throughput improvement**.

Median request latency decreased from 2.036 seconds to 0.518 seconds, a reduction of approximately **74.6%**.

## 5. Analysis

Three observations stand out.

### 5.1 CUDA Graphs significantly improved throughput

CUDA Graph execution consistently outperformed eager execution across all tested concurrency levels.

The improvement ranged from approximately 3.97× to 4.33×.

CUDA Graphs capture sequences of GPU operations and allow them to be replayed with reduced CPU-side launch overhead. This can be particularly beneficial for smaller models, where kernel launch overhead can represent a meaningful portion of inference execution time.

### 5.2 Request latency decreased substantially

Despite processing more aggregate output tokens per second, CUDA Graph execution also reduced median request latency.

At concurrency 8, median latency decreased by approximately 75%.

This demonstrates that the throughput improvement did not come at the cost of increased request latency under this workload.

### 5.3 Performance remained consistent across repeated runs

Three runs were performed for each execution configuration.

CUDA Graph throughput showed a coefficient of variation below approximately 1.6% across the tested concurrency levels.

Eager execution also demonstrated relatively stable throughput, with coefficients of variation below approximately 1.4%.

This provides confidence that the observed difference is not simply the result of one unusually fast benchmark run.

## 6. Limitations

The results should be interpreted within the context of this particular environment and workload.

- The experiment used a relatively small 0.5B parameter model.
- The results were collected on a single consumer GPU.
- The benchmark used a fixed prompt and fixed output length.
- The workload was closed-loop, not an open-loop request-arrival-rate test.
- TTFT was measured at the HTTP client using the first nonempty streamed text chunk.
- The experiment does not isolate GPU kernel execution time from CPU scheduling and other serving overhead.
- Results should not be generalized to larger models, different GPUs, or different inference workloads without additional testing.

## 7. Conclusion

Enabling CUDA Graph execution in vLLM produced a substantial and repeatable improvement in inference performance on the NVIDIA RTX 2070 SUPER.

Across concurrency levels of 1–8:

- Aggregate throughput improved approximately 4.0–4.3×.
- Median request latency decreased approximately 75%.
- Performance remained consistent across three repeated benchmark runs.

This experiment demonstrates the importance of execution-level optimizations in LLM inference and establishes a foundation for further investigation into quantization, memory optimization, and serving efficiency.

## 8. Reproducibility

Raw benchmark results are available in the `results/` directory.

Relevant files:

- `online_benchmark_eager_run1.json`
- `online_benchmark_eager_run2.json`
- `online_benchmark_eager_run3.json`
- `online_benchmark_cuda_graphs.json`
- `online_benchmark_cuda_graphs_run2.json`
- `online_benchmark_cuda_graphs_run3.json`
