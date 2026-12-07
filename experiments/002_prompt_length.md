# Experiment 002: Prompt Length Benchmark

## 1. Objective

Evaluate how input prompt length affects generation performance and GPU memory consumption when running Qwen2.5-0.5B-Instruct with Hugging Face Transformers.

## 2. Environment

| Component | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 2070 SUPER |
| GPU architecture | Turing |
| GPU memory | 8 GB |
| Model | Qwen/Qwen2.5-0.5B-Instruct |
| Framework | Hugging Face Transformers |
| Model precision | FP16 |
| Execution device | CUDA |

## 3. Methodology

The benchmark varied the input sequence length while keeping the requested output length fixed at 128 tokens.

| Parameter | Value |
|---|---:|
| Input lengths | 16, 128, 512, 1,024 tokens |
| Output length | 128 tokens |
| Generation framework | Transformers |
| Precision | FP16 |

The prompts were constructed as synthetic token sequences. The measurements represent total generation latency, not isolated prefill time.

## 4. Results

| Input tokens | Output tokens | Generation latency | Throughput | GPU memory |
|---:|---:|---:|---:|---:|
| 16 | 128 | 2.312s | 55.36 tok/s | 0.93 GB |
| 128 | 128 | 2.289s | 55.92 tok/s | 0.93 GB |
| 512 | 128 | 2.248s | 56.94 tok/s | 0.95 GB |
| 1,024 | 128 | 2.259s | 56.67 tok/s | 0.98 GB |

## 5. Analysis

Across these tested prompt lengths, total generation latency remained in a narrow range of approximately 2.25–2.31 seconds. Throughput also remained relatively stable, between 55.36 and 56.94 output tokens per second.

Measured GPU memory increased slightly as the input sequence grew, from 0.93 GB at 16 input tokens to 0.98 GB at 1,024 input tokens.

These results do not establish that prompt length has no meaningful effect on prefill performance. Because the benchmark measured total generation duration and used a fixed 128-token output, prefill cost was not isolated from decode time. The small model and short output workload may also make differences harder to observe.

## 6. Limitations

- Synthetic token sequences do not represent a broad distribution of real prompts.
- Total generation latency combines prefill and decode.
- Only four input lengths were tested.
- Results are specific to this model, GPU, framework, and workload.

## 7. Conclusion

For this particular workload, increasing prompt length from 16 to 1,024 tokens produced only small changes in total generation latency and measured GPU memory. A dedicated prefill benchmark with more realistic prompts and additional repetitions would be needed to characterize prompt-length scaling more precisely.
