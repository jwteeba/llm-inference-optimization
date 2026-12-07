# Experiment 005: vLLM Offline Batch Benchmark

## 1. Objective

Evaluate how vLLM handles a fixed batch of generation requests and how aggregate output throughput changes as batch size increases.

This experiment provides an initial comparison point for inference-engine scheduling and batching behavior.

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
| Eager execution | Enabled |
| Prefix caching | Disabled |

## 3. Methodology

The benchmark submitted a fixed list of identical prompts to vLLM's offline `LLM.generate()` API. Batch sizes of 1, 2, 4, and 8 were tested. Each request generated 128 output tokens.

Five benchmark runs were performed for each batch size.

The benchmark measured total batch completion time and aggregate output tokens per second. It did not measure individual request TTFT or ITL.

## 4. Results

| Batch size | Average batch latency | P95 batch latency | Aggregate throughput |
|---:|---:|---:|---:|
| 1 | 2.005s | 2.047s | 63.84 tok/s |
| 2 | 2.058s | 2.126s | 124.41 tok/s |
| 4 | 2.139s | 2.210s | 239.31 tok/s |
| 8 | 2.122s | 2.166s | 482.54 tok/s |

## 5. Analysis

Aggregate throughput increased as the number of prompts submitted in each batch increased. At batch size eight, throughput reached 482.54 output tokens per second, approximately 7.56 times the batch-size-one result.

Average batch completion latency remained within approximately 2.0–2.14 seconds across the tested batch sizes. In other words, vLLM processed substantially more total output within a similar batch completion window as batch size increased.

This is consistent with the benefit of scheduling multiple sequences together on the GPU. However, this offline fixed-batch experiment should not be described as a measurement of online continuous-batching performance.

## 6. Limitations

- The benchmark submits a fixed batch of requests rather than simulating requests arriving over time.
- Reported latency is batch completion latency, not individual request latency.
- Five runs per batch size provide a limited sample for estimating tail percentiles.
- The workload uses identical prompts and fixed output lengths.
- Results are specific to the model, GPU, vLLM version, and configuration.

## 7. Conclusion

The offline vLLM benchmark demonstrated substantial aggregate throughput scaling as batch size increased, reaching 482.54 tokens per second at batch size eight. The result motivated a follow-up online HTTP serving benchmark to evaluate concurrent requests through the serving interface.
