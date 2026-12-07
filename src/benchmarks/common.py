"""Shared utilities for all benchmark scripts.

Pure-Python symbols (MODEL_NAME, RESULTS_DIR, percentile, save_json) are
importable in both the llm-inference and llm-vllm conda environments.

TransformersModel and GPUMemorySnapshot are defined only when torch and
transformers are available, and are only used by the Transformers benchmarks.
"""

import json
import math
from pathlib import Path

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
RESULTS_DIR = Path("results")


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile. p is in [0, 100]."""
    if not values:
        raise ValueError("percentile requires a non-empty sequence")
    ordered = sorted(values)
    index = max(0, math.ceil((p / 100) * len(ordered)) - 1)
    return ordered[index]


def save_json(data: dict, filename: str) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / filename
    path.write_text(json.dumps(data, indent=4))
    print(f"Results saved to: {path}")
    return path


# Transformers helpers (torch/transformers environment only)
# These classes are defined only when torch is importable so that
# vllm_batch_benchmark.py and online_benchmark.py can import the pure-Python
# utilities above without triggering an ImportError in the llm-vllm environment.

try:
    import torch
    from dataclasses import dataclass, field
    from transformers import AutoModelForCausalLM, AutoTokenizer

    @dataclass
    class TransformersModel:
        """Load and hold a Transformers causal-LM on GPU in FP16."""

        model_name: str = MODEL_NAME
        max_new_tokens: int = 128

        model: object = field(init=False, repr=False)
        tokenizer: object = field(init=False, repr=False)

        def __post_init__(self) -> None:
            print(f"Loading model: {self.model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16,
                device_map="cuda",
            )
            self.model.eval()
            print("Model loaded.")

        def tokenize(self, text: str) -> dict:
            inputs = self.tokenizer(text, return_tensors="pt")
            return {k: v.to("cuda") for k, v in inputs.items()}

        def generate(self, inputs: dict, **kwargs) -> torch.Tensor:
            with torch.inference_mode():
                return self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    **kwargs,
                )

        def warmup(self, inputs: dict) -> None:
            """Single warm-up pass to initialise GPU execution paths."""
            self.generate(inputs)
            torch.cuda.synchronize()

    @dataclass
    class GPUMemorySnapshot:
        allocated_gb: float
        reserved_gb: float

        @classmethod
        def capture(cls) -> "GPUMemorySnapshot":
            return cls(
                allocated_gb=torch.cuda.max_memory_allocated() / 1024**3,
                reserved_gb=torch.cuda.max_memory_reserved() / 1024**3,
            )

        @classmethod
        def reset_and_capture(cls) -> "GPUMemorySnapshot":
            torch.cuda.reset_peak_memory_stats()
            return cls(allocated_gb=0.0, reserved_gb=0.0)

except ImportError:
    pass
