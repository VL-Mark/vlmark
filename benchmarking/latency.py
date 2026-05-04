import time
import numpy as np
from typing import List
import torch

from benchmarking.base import BaseBenchmark, BenchmarkResult


class LatencyBenchmark(BaseBenchmark):

    def __init__(self, config: dict):
        super().__init__("latency", config)
        self.num_warmup = config.get("num_warmup", 5)
        self.num_runs = config.get("num_runs", 50)
        self.max_new_tokens = config.get("max_new_tokens", 100)

    def run(self, model, dataset) -> BenchmarkResult:
        print(f"\n{'=' * 60}")
        print(f"Latency Benchmark on {model.model_id}")
        print(f"{'=' * 60}")

        test_samples = dataset.get_samples(self.num_warmup + self.num_runs)

        print(f" {self.num_warmup} warm up runs")
        for i in range(self.num_warmup):
            image, prompt = test_samples[i]
            _ = model.inference(image, prompt, max_new_tokens=self.max_new_tokens)

        model.clear_cache()
        model.reset_memory_stats()

        print(f"{self.num_runs} benchmark runs")
        latencies = []

        for i in range(self.num_runs):
            image, prompt = test_samples[self.num_warmup + i]

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            start_time = time.perf_counter()
            output = model.inference(image, prompt, max_new_tokens=self.max_new_tokens)

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            end_time = time.perf_counter()
            latency_ms = (end_time - start_time) * 1000

            latencies.append(latency_ms)

            if (i + 1) % 10 == 0:
                print(f"  Progress: {i + 1}/{self.num_runs} - "
                      f"Current: {latency_ms:.2f}ms")

        metrics = self.calculate_metrics(latencies)

        memory_stats = model.get_memory_usage()

        self.print_summary(metrics, memory_stats)

        return BenchmarkResult(
            benchmark_name=self.name,
            model_name=model.model_id,
            model_implementation=model.implementation_type,
            metrics={**metrics, **memory_stats},
            metadata={
                "num_warmup": self.num_warmup,
                "num_runs": self.num_runs,
                "max_new_tokens": self.max_new_tokens,
            }
        )

    def calculate_metrics(self, latencies: List[float]) -> dict:
        latencies_array = np.array(latencies)

        return {
            "mean_latency_ms": float(np.mean(latencies_array)),
            "median_latency_ms": float(np.median(latencies_array)),
            "std_latency_ms": float(np.std(latencies_array)),
            "min_latency_ms": float(np.min(latencies_array)),
            "max_latency_ms": float(np.max(latencies_array)),
            "p95_latency_ms": float(np.percentile(latencies_array, 95)),
            "p99_latency_ms": float(np.percentile(latencies_array, 99)),
        }

    def print_summary(self, metrics: dict, memory_stats: dict) -> None:
        print(f"\n{'=' * 60}")
        print("Latency Benchmark")
        print(f"{'=' * 60}")
        print(f"Mean:     {metrics['mean_latency_ms']:.2f} ms")
        print(f"Median:   {metrics['median_latency_ms']:.2f} ms")
        print(f"Std Dev:  {metrics['std_latency_ms']:.2f} ms")
        print(f"Min:      {metrics['min_latency_ms']:.2f} ms")
        print(f"Max:      {metrics['max_latency_ms']:.2f} ms")
        print(f"P95:      {metrics['p95_latency_ms']:.2f} ms")
        print(f"P99:      {metrics['p99_latency_ms']:.2f} ms")

        if memory_stats:
            print(f"\nMemory Usage:")
            print(f"Peak:     {memory_stats.get('max_allocated_gb', 0):.2f} GB")
            print(f"Current:  {memory_stats.get('allocated_gb', 0):.2f} GB")

        print(f"{'=' * 60}\n")
