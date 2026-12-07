# Experiment 006: Online vLLM HTTP Serving Benchmark

## 1. Objective

Establish an online serving baseline for vLLM using its OpenAI-compatible HTTP API.

Unlike the offline batch experiment, this benchmark submits requests through the HTTP serving interface and measures request-level latency, TTFT, and aggregate output throughput under concurrent client load.

## 2. Environment

| Component | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 2070 SUPER |
| GPU architecture | Turing |
| Model | Qwen/Qwen2.5-0.5B-Instruct |
| Inference engine | vLLM 0.34.0 |
| Precision | FP16 |
| Maximum model length | 2,048 tokens |
| Maximum sequences | 8 |
| GPU memory utilization setting | 0.55 |
| Server | OpenAI-compatible HTTP API |
| Host / port | 127.0.0.1:8000 |
| Execution mode | Eager (`--enforce-eager`) |

## 3. Methodology

A custom asynchronous Python client using `httpx` sent streaming completion requests to the vLLM server.

Concurrency levels of 1, 2, 4, and 8 were tested. Each level processed 30 requests, with 128 requested output tokens per request. A warmup request was performed at each concurrency level and excluded from the reported measurements.

The workload was closed-loop: each worker submitted its next request after its previous request completed. It was not an open-loop test with a fixed request arrival rate.

### Metrics

- Aggregate output throughput: generated output tokens divided by total benchmark duration.
- Request P50/P95: percentiles of end-to-end request latency.
- P50 TTFT: median time from request submission until the first nonempty streamed text chunk.

The client counted output tokens using the Hugging Face tokenizer after collecting the streamed response. Stream chunk boundaries are not guaranteed to correspond one-to-one with generated tokens, so chunk intervals are not reported as token-level ITL.

## 4. Results

The following values are averages across three eager-mode benchmark runs.

| Concurrency | Aggregate throughput | P50 request latency | P95 request latency | P50 TTFT |
|---:|---:|---:|---:|---:|
| 1 | 65.18 tok/s | 1.959s | 2.051s | 36.3ms |
| 2 | 127.35 tok/s | 2.008s | 2.090s | 43.7ms |
| 4 | 238.84 tok/s | 2.003s | 2.067s | 55.7ms |
| 8 | 466.81 tok/s | 2.036s | 2.113s | 60.3ms |

## 5. Analysis

Aggregate throughput increased with concurrency, reaching 466.81 output tokens per second at concurrency eight.

Median request latency remained close to two seconds across the tested concurrency levels. P50 TTFT increased from approximately 36ms at concurrency one to approximately 60ms at concurrency eight, indicating some additional initial response delay under higher concurrent load.

These measurements establish an online eager-mode baseline for the subsequent CUDA Graph comparison.

The online results are also broadly consistent with the earlier offline vLLM batch benchmark in terms of aggregate throughput at higher concurrency. However, the two experiments use different interfaces and measurement methods and should not be treated as directly interchangeable.

## 6. Limitations

- The workload is closed-loop, not open-loop.
- The benchmark uses one fixed prompt and a fixed requested output length.
- TTFT is measured at the client using the first nonempty streamed text chunk.
- Output token counts are computed after collecting response text.
- GPU memory was sampled before and after the test, not continuously to capture peak usage.
- Results are specific to this model, hardware, server configuration, and software version.

## 7. Conclusion

The online HTTP benchmark established an eager-mode serving baseline of approximately 467 aggregate output tokens per second at concurrency eight, while maintaining median request latency near two seconds.

This benchmark provides the reference workload and measurement approach for Experiment 007, which compares eager execution with CUDA Graph execution.
