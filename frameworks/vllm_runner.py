from typing import Optional

from frameworks.base import FrameworkRunner, FrameworkBenchmarkResult


class VLLMRunner(FrameworkRunner):

    def __init__(self, framework_config: dict, model_config: dict):
        super().__init__("vllm", framework_config, model_config)

    def check_available(self) -> bool:
        try:
            import vllm  # noqa: F401
            return True
        except ImportError:
            return False

    def prepare_model(self, model_key: str) -> Optional[str]:
        return None

    def run_benchmark(
        self,
        model_key: str,
        input_length: int,
        output_length: int,
        num_runs: int,
        warmup_runs: int,
        **kwargs,
    ) -> FrameworkBenchmarkResult:
        from benchmarking.combined import run_inference_benchmark

        gpu_mem_util = kwargs.get("gpu_mem_util")
        image_path = kwargs.get("image_path", "data/cat.jpg")
        max_model_len = kwargs.get("max_model_len", self.model_config.get("engine_args", {}).get("max_model_len"))

        raw = run_inference_benchmark(
            model_key=model_key,
            gpu_mem_util=gpu_mem_util,
            desired_input_length=input_length,
            output_len=output_length,
            run_amount=num_runs,
            warmup_run_amount=warmup_runs,
            display_results=False,
            image_path=image_path,
            max_model_len=max_model_len,
        )

        if raw is None:
            return FrameworkBenchmarkResult(
                framework="vllm",
                model_key=model_key,
                input_length=input_length,
                output_length=output_length,
                metrics={},
                metadata={"error": "run_inference_benchmark returned None"},
            )

        manual = raw.get("manual_stats", {})
        metrics = {}
        if "e2e_manual" in manual:
            metrics["e2e_latency"] = manual["e2e_manual"]
        if "tps" in manual:
            metrics["throughput_tps"] = manual["tps"]
        for key in ("ttft", "prefill", "decode", "inter_token_latency"):
            if key in manual:
                metrics[key] = manual[key]
        if raw.get("memory_stats"):
            metrics["memory"] = raw["memory_stats"]
        if raw.get("power_stats"):
            metrics["power"] = raw["power_stats"]

        return FrameworkBenchmarkResult(
            framework="vllm",
            model_key=model_key,
            input_length=input_length,
            output_length=output_length,
            metrics=metrics,
            framework_native=raw.get("vllm_metrics", []),
            metadata={"gpu_mem_util": gpu_mem_util, "max_model_len": max_model_len},
        )
