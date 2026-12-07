# LLM Inference Optimization

A hands-on engineering project investigating techniques for improving Large Language Model (LLM) inference performance.

The project explores inference throughput, latency, GPU memory utilization, concurrency, batching, and execution optimizations using open-weight models and local GPU hardware.

Experiments use repeatable benchmarks to measure the impact of individual optimization techniques and understand the trade-offs between inference performance and resource utilization.

## Project Objectives

- Understand LLM inference performance characteristics.
- Establish reproducible inference performance baselines.
- Investigate prefill and decode performance.
- Evaluate concurrent inference workloads.
- Compare inference frameworks and execution strategies.
- Measure the impact of batching and CUDA Graphs.
- Investigate quantization and GPU memory optimization.

## Hardware and Software

| Component | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 2070 SUPER |
| GPU Architecture | Turing |
| GPU Memory | 8 GB |
| Operating System | Linux |
| Python | 3.12 |
| PyTorch | 2.14.x |
| Transformers | Hugging Face |
| Inference Engine | vLLM 0.34.0 |
| Model | Qwen/Qwen2.5-0.5B-Instruct |
| Model Precision | FP16 |

## Environment Setup

This project uses two separate Conda environments to isolate the Transformers and vLLM inference stacks and avoid PyTorch/CUDA dependency conflicts.

### 1. Transformers Environment

Used for:
- FP16 baseline benchmarking
- Prompt-length benchmarking
- TTFT and inter-token latency measurements
- Concurrent generation experiments

**Create the environment (if needed):**

```bash
conda create -n llm-inference python=3.12 -y
conda activate llm-inference
```

**Install dependencies:**

```bash
pip install torch
pip install transformers accelerate safetensors sentencepiece
pip install httpx numpy
```

For GPU acceleration, install a PyTorch build compatible with your NVIDIA driver and CUDA environment.

### 2. vLLM Environment

Used for:
- Offline batch inference benchmarking
- Online HTTP serving benchmarks
- Eager execution benchmarking
- CUDA Graph benchmarking

**Create the environment (if needed):**

```bash
conda create -n llm-vllm python=3.12 -y
conda activate llm-vllm
```

**Install vLLM:**

```bash
uv pip install vllm --torch-backend=auto
```

**Install additional benchmark dependencies:**

```bash
pip install httpx numpy transformers accelerate safetensors sentencepiece
```

The vLLM installation manages its compatible PyTorch dependency. Avoid independently upgrading PyTorch afterward without checking compatibility.

### 3. Verify GPU Availability

Run this command in either environment:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not detected')"
```

Expected hardware:

- GPU: NVIDIA GeForce RTX 2070 SUPER
- GPU Memory: 8 GB
- Compute Capability: 7.5

### 4. Requirements

The project's `requirements.txt` records the common Python dependencies. PyTorch and vLLM installation should be handled separately when reproducing the GPU environments because their CUDA and version requirements are platform-dependent.

## Experiments

Each experiment has a Markdown report documenting its objective, methodology, configuration, results, and analysis.

| # | Experiment | Benchmark Implementation | Status |
|---|---|---|---|
| 001 | Transformers FP16 Baseline | [`baseline.py`](src/benchmarks/baseline.py) | Complete |
| 002 | Prompt Length Benchmark | [`prompt_length_benchmark.py`](src/benchmarks/prompt_length_benchmark.py) | Complete |
| 003 | TTFT and ITL Benchmark | [`latency_benchmark.py`](src/benchmarks/latency_benchmark.py) | Complete |
| 004 | Transformers Concurrency | [`concurrency_benchmark.py`](src/benchmarks/concurrency_benchmark.py) | Complete |
| 005 | vLLM Batch Benchmark | [`vllm_batch_benchmark.py`](src/benchmarks/vllm_batch_benchmark.py) | Complete |
| 006 | Online vLLM Benchmark | [`online_benchmark.py`](src/benchmarks/online_benchmark.py) | Complete |
| 007 | CUDA Graphs | [`online_benchmark.py`](src/benchmarks/online_benchmark.py) | Complete |
| 008 | Quantization | TBD | Planned |

Detailed experiment reports are available in [`experiments/`](experiments/).

## Performance Highlights

### CUDA Graphs vs. Eager Execution

Experiment 007 evaluates the impact of CUDA Graph execution on online inference performance using vLLM.

**Benchmark configuration:**
- GPU: NVIDIA RTX 2070 SUPER
- Model: Qwen2.5-0.5B-Instruct
- Precision: FP16
- Inference engine: vLLM 0.34.0
- Output length: 128 tokens per request
- Concurrency: 1, 2, 4, and 8
- Repeated runs: 3 per execution mode

#### Aggregate Throughput

| Concurrency | Eager (tok/s) | CUDA Graphs (tok/s) | Improvement |
|---:|---:|---:|---:|
| 1 | 65.18 | 282.50 | 4.33× |
| 2 | 127.35 | 536.32 | 4.21× |
| 4 | 238.84 | 986.10 | 4.13× |
| 8 | 466.81 | 1,853.90 | 3.97× |

#### Key Findings

- CUDA Graph execution improved aggregate throughput by approximately 4×.
- Median request latency decreased by approximately 75%.
- Performance improvements remained consistent across three repeated benchmark runs.

See [`Experiment 007: CUDA Graphs`](experiments/007_cuda_graphs.md) for detailed methodology and analysis.

## Performance Metrics

| Metric | Description |
|---|---|
| TTFT | Time to First Token |
| ITL | Inter-Token Latency |
| TPOT | Time Per Output Token |
| P50/P95 Latency | Median and 95th-percentile request latency |
| Throughput | Generated output tokens per second |
| GPU Memory | GPU memory allocated and reserved during inference |

## Repository Structure

```text
llm-inference-optimization/
│
├── README.md
│
├── src/
│   └── benchmarks/
│       ├── baseline.py
│       ├── concurrency_benchmark.py
│       ├── latency_benchmark.py
│       ├── online_benchmark.py
│       ├── prompt_length_benchmark.py
│       └── vllm_batch_benchmark.py
│
├── configs/
│
├── experiments/
│   ├── 001_transformers_fp16_baseline.md
│   ├── 002_prompt_length.md
│   ├── 003_ttft_itl.md
│   ├── 004_transformers_concurrency.md
│   ├── 005_vllm_batch_benchmark.md
│   ├── 006_online_vllm_benchmark.md
│   └── 007_cuda_graphs.md
│
├── results/
│
└── requirements.txt
```

## Reproducing Experiments

Benchmark implementations are located in `src/benchmarks/`.

Experiment reports in `experiments/` describe the corresponding benchmark methodology and results.

Raw benchmark outputs are stored in `results/` to support independent inspection and comparison.

Refer to individual experiment reports for configuration details and execution methodology.

## Future Work

- Evaluate INT8 and INT4 quantization.
- Compare memory consumption across precision formats.
- Investigate KV cache memory utilization.
- Explore continuous batching and scheduling strategies.
- Evaluate performance under different request arrival patterns.
- Investigate inference performance across different model sizes.

## Disclaimer

This project is an independent engineering investigation conducted on my local computer. Results are specific to the documented model, hardware, software versions, and benchmark workloads.