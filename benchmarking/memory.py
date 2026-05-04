import torch
import gc

from benchmarking.base import BaseBenchmark, BenchmarkResult


class MemoryBenchmark(BaseBenchmark):

    def __init__(self, config: dict):
        super().__init__("memory", config)
        self.max_new_tokens = config.get("max_new_tokens", 100)

    def run(self, model, dataset) -> BenchmarkResult:
        print(f"\n{'=' * 60}")
        print(f"Memory Benchmark: {model.model_id}")
        print(f"{'=' * 60}")

        if not torch.cuda.is_available():
            print("CUDA not available")
            return BenchmarkResult(
                benchmark_name=self.name,
                model_name=model.model_id,
                metrics={},
                metadata={"error": "CUDA not available"},
                model_implementation=model.implementation_type
            )

        gc.collect()
        model.clear_cache()
        torch.cuda.reset_peak_memory_stats()

        baseline_memory = torch.cuda.memory_allocated() / 1e9
        print(f"Baseline (model loaded): {baseline_memory:.2f} GB")

        sample = dataset.get_samples(1)[0]
        image, prompt = sample

        _ = model.inference(image, prompt, max_new_tokens=self.max_new_tokens)

        peak_memory = torch.cuda.max_memory_allocated() / 1e9
        current_memory = torch.cuda.memory_allocated() / 1e9
        reserved_memory = torch.cuda.memory_reserved() / 1e9

        metrics = {
            "baseline_memory_gb": baseline_memory,
            "peak_memory_gb": peak_memory,
            "current_memory_gb": current_memory,
            "reserved_memory_gb": reserved_memory,
            "inference_overhead_gb": peak_memory - baseline_memory,
            "memory_efficiency": (current_memory / reserved_memory) * 100 if reserved_memory > 0 else 0,
        }

        self.print_summary(metrics)

        return BenchmarkResult(
            benchmark_name=self.name,
            model_name=model.model_id,
            model_implementation=model.implementation_type,
            metrics=metrics,
            metadata={"max_new_tokens": self.max_new_tokens}
        )

    def print_summary(self, metrics: dict) -> None:
        print(f"\n{'=' * 60}")
        print("Memory Benchmark")
        print(f"{'=' * 60}")
        print(f"Baseline:          {metrics['baseline_memory_gb']:.2f} GB")
        print(f"Peak:              {metrics['peak_memory_gb']:.2f} GB")
        print(f"Current:           {metrics['current_memory_gb']:.2f} GB")
        print(f"Reserved:          {metrics['reserved_memory_gb']:.2f} GB")
        print(f"Inference Overhead: {metrics['inference_overhead_gb']:.2f} GB")
        print(f"Memory Efficiency: {metrics['memory_efficiency']:.1f}%")
        print(f"{'=' * 60}\n")
