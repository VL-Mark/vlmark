import time
import torch
from tqdm import tqdm

from benchmarking.base import BaseBenchmark, BenchmarkResult


class ThroughputBenchmark(BaseBenchmark):

    def __init__(self, config: dict):
        super().__init__("throughput", config)
        self.batch_sizes = config.get("batch_sizes", [1, 2, 4])
        self.duration_seconds = config.get("duration_seconds", 30)
        self.max_new_tokens = config.get("max_new_tokens", 100)

    def run(self, model, dataset) -> BenchmarkResult:
        print(f"\n{'=' * 60}")
        print(f"Throughput Benchmark: {model.model_id}")
        print(f"{'=' * 60}")

        all_metrics = {}

        for batch_size in self.batch_sizes:
            print(f"\n Batch size: {batch_size}")
            metrics = self.benchmark_batch_size(model, dataset, batch_size)

            for key, value in metrics.items():
                all_metrics[f"{key}_bs{batch_size}"] = value

        return BenchmarkResult(
            benchmark_name=self.name,
            model_name=model.model_id,
            model_implementation=model.implementation_type,
            metrics=all_metrics,
            metadata={
                "batch_sizes": self.batch_sizes,
                "duration_seconds": self.duration_seconds,
                "max_new_tokens": self.max_new_tokens,
            }
        )

    def benchmark_batch_size(self, model, dataset, batch_size: int) -> dict:
        start_time = time.time()
        total_images = 0
        total_tokens = 0
        iterations = 0

        samples = dataset.get_samples(batch_size)
        images = [s[0] for s in samples]
        prompts = [s[1] for s in samples]
        _ = model.batch_inference(images, prompts, max_new_tokens=self.max_new_tokens)

        model.clear_cache()

        pbar = tqdm(total=self.duration_seconds, desc=f"BS={batch_size}", unit="s")

        while time.time() - start_time < self.duration_seconds:
            samples = dataset.get_samples(batch_size)
            images = [s[0] for s in samples]
            prompts = [s[1] for s in samples]

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            iter_start = time.time()
            outputs = model.batch_inference(
                images, prompts, max_new_tokens=self.max_new_tokens
            )

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            iter_time = time.time() - iter_start

            total_images += batch_size
            total_tokens += sum(len(out.split()) for out in outputs)
            iterations += 1

            pbar.update(iter_time)

        pbar.close()

        elapsed_time = time.time() - start_time

        metrics = {
            "images_per_second": total_images / elapsed_time,
            "tokens_per_second": total_tokens / elapsed_time,
            "iterations": iterations,
            "elapsed_seconds": elapsed_time,
        }

        print(f"  Images/sec: {metrics['images_per_second']:.2f}")
        print(f"  Tokens/sec: {metrics['tokens_per_second']:.2f}")

        return metrics
