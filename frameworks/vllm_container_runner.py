import time
import base64
from pathlib import Path
from typing import Optional

import shutil

from frameworks.base import FrameworkRunner, FrameworkBenchmarkResult
from frameworks.process_utils import run_subprocess, wait_for_http, docker_run, docker_stop


class VLLMContainerRunner(FrameworkRunner):

    def __init__(self, framework_config: dict, model_config: dict):
        super().__init__("vllm_container", framework_config, model_config)
        self.container_id = None
        self.port = framework_config.get("port", 8000)
        self.image = framework_config.get("default_image", "nvcr.io/nvidia/vllm:26.02-py3")

    def check_available(self) -> bool:
        return shutil.which("docker") is not None

    def prepare_model(self, model_key: str) -> Optional[str]:
        return None

    def start_container(self, model_name: str, engine_args: dict):
        args = [
            "vllm", "serve", model_name,
            "--host", "0.0.0.0",
            "--port", str(self.port),
            "--dtype", "auto",
            "--trust-remote-code",
        ]

        gpu_mem = engine_args.get("gpu_memory_utilization", 0.9)
        args.extend(["--gpu-memory-utilization", str(gpu_mem)])

        max_model_len = engine_args.get("max_model_len")
        if max_model_len is not None:
            args.extend(["--max-model-len", str(max_model_len)])

        hf_cache = self.framework_config.get("hf_cache", "/root/.cache/huggingface")
        volumes = {hf_cache: "/root/.cache/huggingface"}

        env = {
            "NVIDIA_VISIBLE_DEVICES": "all",
            **self.framework_config.get("env", {}),
        }

        extra_docker_args = [
            "--shm-size", "16g",
            "--ulimit", "memlock=-1",
            "--ulimit", "stack=67108864",
        ]

        self.container_id = docker_run(
            image=self.image,
            args=args,
            network="host",
            volumes=volumes,
            env=env,
            extra_docker_args=extra_docker_args,
        )

        print(f"Waiting for vLLM container on port {self.port}")
        wait_for_http("localhost", self.port, timeout=600)
        print("vLLM container ready")

    def stop_container(self):
        if self.container_id:
            docker_stop(self.container_id)
            self.container_id = None

    def run_benchmark(
        self,
        model_key: str,
        input_length: int,
        output_length: int,
        num_runs: int,
        warmup_runs: int,
        **kwargs,
    ) -> FrameworkBenchmarkResult:
        import requests

        from utility.hardware import TegraPowerMonitor, tegrastats_available, gpu_memory_used_gb

        model_name = self.model_config.get("model_name", model_key)
        engine_args = self.model_config.get("engine_args", {})

        baseline_gb = gpu_memory_used_gb()
        monitor = None
        try:
            self.start_container(model_name, engine_args)

            from utility.prompt import build_exact_token_prompt
            print(f"Building text prompt of ~{input_length} tokens using {model_name} tokenizer...")
            prompt_text = build_exact_token_prompt(model_name, input_length)

            image_path = kwargs.get("image_path", "data/cat.jpg")
            image_bytes = Path(image_path).read_bytes()
            image_b64 = base64.b64encode(image_bytes).decode("utf-8")
            image_data_url = f"data:image/jpeg;base64,{image_b64}"

            api_url = f"http://localhost:{self.port}/v1/chat/completions"
            request_body = {
                "model": model_name,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": image_data_url}},
                            {"type": "text", "text": prompt_text},
                        ],
                    }
                ],
                "max_tokens": output_length,
                "temperature": 0.0,
                "ignore_eos": True,
            }

            #warmup
            print(f"Warming up for {warmup_runs} runs")
            for _ in range(warmup_runs):
                resp = requests.post(api_url, json=request_body, timeout=300)
                resp.raise_for_status()

            # actual_input_tokens includes image tokens
            actual_input_tokens = resp.json().get("usage", {}).get("prompt_tokens")
            print(f"Actual prompt tokens (text + image): {actual_input_tokens}")

            if tegrastats_available():
                monitor = TegraPowerMonitor()
                monitor.start()

            #benchmark runs
            print(f"Running benchmark for {num_runs} runs")
            latencies = []
            token_counts = []

            for i in range(num_runs):
                start = time.perf_counter()
                resp = requests.post(api_url, json=request_body, timeout=300)
                end = time.perf_counter()
                resp.raise_for_status()

                result = resp.json()
                latency = end - start
                n_tokens = result.get("usage", {}).get("completion_tokens", output_length)

                latencies.append(latency)
                token_counts.append(n_tokens)
                print(f"Run {i + 1}: {latency:.4f}s | {n_tokens} tokens | {n_tokens / latency:.2f} tok/s")

            #prometheus metrics
            vllm_timing = {}
            prometheus_raw = ""
            try:
                metrics_resp = requests.get(f"http://localhost:{self.port}/metrics", timeout=10)
                if metrics_resp.status_code == 200:
                    prometheus_raw = metrics_resp.text
                    from utility.metrics import parse_prometheus_histograms, stats_from_histogram
                    timing_metrics = {
                        "vllm:time_to_first_token_seconds":  "ttft",
                        "vllm:request_prefill_time_seconds": "prefill",
                        "vllm:request_decode_time_seconds":  "decode",
                        "vllm:request_queue_time_seconds":   "queue",
                        "vllm:inter_token_latency_seconds":  "inter_token_latency",
                        "vllm:e2e_request_latency_seconds":  "e2e_vllm",
                    }
                    histograms = parse_prometheus_histograms(prometheus_raw, set(timing_metrics))
                    for metric_name, label in timing_metrics.items():
                        h = histograms.get(metric_name)
                        if h:
                            stats = stats_from_histogram(h)
                            if stats:
                                vllm_timing[label] = stats
            except Exception as e:
                print(f"Failed to scrape/parse metrics: {e}")

            if monitor:
                monitor.stop()

            #calculate stats
            from utility.metrics import calculate_statistics
            lat_stats = calculate_statistics(latencies)
            per_run_tps = [t / l for t, l in zip(token_counts, latencies)]
            tps_stats = calculate_statistics(per_run_tps)

            metrics = {
                "e2e_latency": {
                    "mean": lat_stats["mean"],
                    "p95": lat_stats["p95"],
                    "p99": lat_stats["p99"],
                },
                "throughput_tps": {
                    "mean": tps_stats["mean"],
                    "p95": tps_stats["p95"],
                    "p99": tps_stats["p99"],
                },
                **vllm_timing,
            }
            if monitor:
                metrics["memory"] = monitor.memory_stats(baseline_gb)
                metrics["power"] = monitor.power_stats()
                monitor = None

            return FrameworkBenchmarkResult(
                framework="vllm_container",
                model_key=model_key,
                input_length=input_length,
                output_length=output_length,
                metrics=metrics,
                framework_native={"vllm_timing": vllm_timing},
                metadata={
                    "image": self.image,
                    "port": self.port,
                    "engine_args": engine_args,
                    "actual_input_tokens": actual_input_tokens,
                    "actual_output_tokens": int(sum(token_counts) / len(token_counts)) if token_counts else None,
                },
            )

        except Exception as e:
            print(f"Error during container benchmark {e}")
            return FrameworkBenchmarkResult(
                framework="vllm_container",
                model_key=model_key,
                input_length=input_length,
                output_length=output_length,
                metrics={},
                metadata={"error": str(e)},
            )
        finally:
            if monitor:
                monitor.stop()
            self.stop_container()
