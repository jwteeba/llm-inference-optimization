# Experiment 001: Transformers FP16 Baseline

## 1. Objective

Establish a baseline for local LLM inference using Hugging Face Transformers and FP16 model precision.

This experiment measures generation latency, output throughput, and GPU memory consumption before applying inference optimizations.

The results provide a reference point for evaluating subsequent experiments.

## 2. Environment

| Component | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 2070 SUPER |
| GPU Architecture | Turing |
| GPU Memory | 8 GB |
| Model | Qwen/Qwen2.5-0.5B-Instruct |
| Framework | Hugging Face Transformers |
| PyTorch | 2.14.1+cu132 |
| Model Precision | FP16 |

## 3. Methodology

The model was loaded locally using Hugging Face Transformers and executed on the GPU.

A fixed prompt was used to evaluate autoregressive text generation.

### Benchmark Configuration

| Parameter | Value |
|---|---:|
| Input prompt length | 15 tokens |
| Output length | 128 tokens |
| Benchmark runs | 5 |
| Warmup | Performed before measurement |
| Precision | FP16 |
| Execution device | CUDA |

Generation latency was measured after warmup. GPU memory allocation and reservation were monitored during execution.

## 4. Results

| Metric | Result |
|---|---:|
| Average generation latency | 2.379 seconds |
| Output throughput | 53.81 tokens/sec |
| Peak GPU allocated memory | 0.93 GB |
| Peak GPU reserved memory | 0.94 GB |

## 5. Analysis

The FP16 baseline achieved approximately 53.81 generated tokens per second on the RTX 2070 SUPER.

Peak allocated GPU memory was approximately 0.93 GB for this model and workload.

These results establish a reference point for subsequent experiments involving prompt length, concurrency, inference engines, and execution optimizations.

The measured generation latency represents the overall generation duration for the benchmark, not isolated time to first token or inter-token latency.

## 6. Limitations

- The experiment uses a relatively small 0.5B parameter model.
- The workload uses a single fixed prompt.
- Results are specific to the GPU, software versions, and generation configuration.
- The benchmark measures total generation duration rather than separately measuring prefill and decode performance.

## 7. Conclusion

This experiment establishes the initial FP16 inference baseline using Hugging Face Transformers.

The measured throughput of 53.81 tokens/sec and peak allocated GPU memory of 0.93 GB provide reference metrics for evaluating subsequent inference optimizations.