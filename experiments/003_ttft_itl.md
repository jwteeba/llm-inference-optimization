# Experiment 003: TTFT and Inter-Token Latency

## 1. Objective

Investigate how input prompt length affects time to first token (TTFT) and inter-token latency (ITL) during autoregressive generation.

Separating these measurements helps distinguish the initial prompt-processing phase from subsequent token generation.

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

The benchmark varied input prompt length while keeping output length fixed. TTFT and token-generation intervals were collected by the benchmark implementation.

| Parameter | Value |
|---|---:|
| Input lengths | 16, 128, 512, 1,024 tokens |
| Output length | 128 tokens |
| Precision | FP16 |

TTFT is the measured delay before the first generated token. ITL represents the interval between generated tokens. TPOT (time per output token) is reported here using the benchmark's average per-token decode interval.

## 4. Results

| Input tokens | TTFT | Average ITL | P95 ITL | TPOT |
|---:|---:|---:|---:|---:|
| 16 | 20.5ms | 18.2ms | 19.5ms | 18.2ms |
| 128 | 20.1ms | 17.7ms | 18.9ms | 17.7ms |
| 512 | 22.6ms | 17.5ms | 18.3ms | 17.5ms |
| 1,024 | 38.1ms | 17.6ms | 19.0ms | 17.6ms |

## 5. Analysis

TTFT increased from 20.5ms at 16 input tokens to 38.1ms at 1,024 input tokens. This is an increase of approximately 86%.

By comparison, average ITL remained relatively stable, between 17.5ms and 18.2ms. This suggests that, for this test, increasing prompt length affected the initial response delay more than the steady-state decode interval.

The observed average decode interval corresponds to roughly 55–57 generated tokens per second.

## 6. Measurement Notes and Limitations

- These values reflect the instrumentation and timing method in the original benchmark script.
- Token-level streaming timestamps are preferable for precise ITL measurements; HTTP or text-chunk boundaries should not automatically be treated as token boundaries.
- The benchmark uses one model and a limited set of prompt lengths.
- Results should not be generalized to larger models or other GPU architectures without further testing.

## 7. Conclusion

The measurements show a noticeable increase in TTFT at the longest tested prompt length, while decode intervals remained comparatively stable. This illustrates why TTFT and ITL should be measured separately rather than relying only on end-to-end generation latency.
