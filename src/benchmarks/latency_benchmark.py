import statistics
import time

import torch
from transformers.generation.streamers import BaseStreamer

from common import GPUMemorySnapshot, TransformersModel, MODEL_NAME, percentile

PROMPT_LENGTHS = [16, 128, 512, 1024]
OUTPUT_TOKENS = 128
NUM_RUNS = 5

_BASE_TEXT = (
    "Large language model inference involves "
    "processing input tokens and generating output tokens. "
) * 500


class TimestampStreamer(BaseStreamer):
    """Record the wall-clock time at which each generated token is emitted."""

    def __init__(self) -> None:
        self.timestamps: list[float] = []
        self._prompt_received = False

    def put(self, value) -> None:
        if not self._prompt_received:
            self._prompt_received = True
            return
        self.timestamps.append(time.perf_counter())

    def end(self) -> None:
        pass

    def reset(self) -> None:
        self.timestamps = []
        self._prompt_received = False


def _measure_run(bench: TransformersModel, inputs: dict) -> dict:
    streamer = TimestampStreamer()

    torch.cuda.synchronize()
    start = time.perf_counter()

    bench.generate(inputs, streamer=streamer)

    torch.cuda.synchronize()

    ts = streamer.timestamps
    if not ts:
        raise RuntimeError("No generated tokens were captured by the streamer.")

    ttft = ts[0] - start
    itls = [ts[i] - ts[i - 1] for i in range(1, len(ts))]
    tpot = (ts[-1] - ts[0]) / len(itls) if itls else 0.0

    return {"ttft": ttft, "itls": itls, "tpot": tpot}


def main():
    bench = TransformersModel(model_name=MODEL_NAME, max_new_tokens=OUTPUT_TOKENS)
    all_tokens = bench.tokenizer(_BASE_TEXT, return_tensors="pt")["input_ids"]

    print("\n========== TTFT / ITL BENCHMARK ==========")
    print(f"{'Input':>8} {'TTFT':>10} {'Avg ITL':>10} {'P95 ITL':>10} {'TPOT':>10}")

    for prompt_length in PROMPT_LENGTHS:
        input_ids = all_tokens[:, :prompt_length].to("cuda")
        inputs = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}

        bench.warmup(inputs)
        GPUMemorySnapshot.reset_and_capture()

        all_ttft: list[float] = []
        all_itl: list[float] = []
        all_tpot: list[float] = []

        for _ in range(NUM_RUNS):
            run = _measure_run(bench, inputs)
            all_ttft.append(run["ttft"])
            all_itl.extend(run["itls"])
            all_tpot.append(run["tpot"])

        print(
            f"{prompt_length:>8} "
            f"{statistics.mean(all_ttft):>9.4f}s "
            f"{statistics.mean(all_itl):>9.4f}s "
            f"{percentile(all_itl, 95):>9.4f}s "
            f"{statistics.mean(all_tpot):>9.4f}s"
        )


if __name__ == "__main__":
    main()
