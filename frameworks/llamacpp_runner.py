import base64
import os
import queue
import re
import shutil
import subprocess
import threading
import time

import requests

from frameworks.base import FrameworkRunner, FrameworkBenchmarkResult


class LlamaCppRunner(FrameworkRunner):

    def __init__(self, framework_config: dict, model_config: dict):
        super().__init__("llamacpp", framework_config, model_config)
        self.server_process = None
        self.port = self.framework_config.get("port", 8090)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def check_available(self) -> bool:
        binary = self.framework_config.get("server_binary", "llama-server")
        return shutil.which(binary) is not None or os.path.isfile(binary)

    def build_model_args(self, model_key: str) -> list[str]:
        llamacpp_cfg = self.model_config.get("frameworks", {}).get("llamacpp", {})
        hf_model = llamacpp_cfg.get("hf_model")

        if hf_model:
            return ["-hf", hf_model]

        gguf_path = llamacpp_cfg.get("gguf_path")
        mmproj_path = llamacpp_cfg.get("mmproj_path")
        for label, path in [("gguf_path", gguf_path), ("mmproj_path", mmproj_path)]:
            if not path:
                raise FileNotFoundError(
                    f"No {label} for {model_key}. Set hf_model or both gguf_path and mmproj_path "
                    f"under models.{model_key}.frameworks.llamacpp in benchmark_models.yaml"
                )
            if not os.path.isfile(path):
                raise FileNotFoundError(f"{label} not found at {path}")
        return ["-m", gguf_path, "--mmproj", mmproj_path]

    def prepare_model(self, model_key: str) -> None:
        self.build_model_args(model_key)  # validates config early

    def start_server(self, model_key: str, context_size: int, ngl: int) -> None:
        binary = self.framework_config.get("server_binary", "llama-server")

        cmd = (
            [binary]
            + self.build_model_args(model_key)
            + [
                "--port", str(self.port),
                "-ngl", str(ngl),
                "-c", str(context_size),
                "--flash-attn", "on",
                "--metrics",
            ]
        )

        print(f"Starting llama-server: {' '.join(cmd)}")
        self.server_process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.wait_for_server()

    def wait_for_server(self, silence_timeout: int = 60) -> None:
        print(f"Waiting for llama-server to be ready on port {self.port}...")

        output_q: queue.Queue = queue.Queue()

        def reader(stream, q):
            for line in stream:
                q.put(line)

        stderr_thread = threading.Thread(
            target=reader, args=(self.server_process.stderr, output_q), daemon=True
        )
        stderr_thread.start()

        last_activity = time.monotonic()

        while True:
            #drain any queued output and update activity timestamp
            try:
                while True:
                    line = output_q.get_nowait()
                    #print(f"  [llama-server] {line.decode(errors='replace').rstrip()}")
                    last_activity = time.monotonic()
            except queue.Empty:
                pass

            #check if dead
            if self.server_process.poll() is not None:
                remaining = []
                try:
                    while True:
                        remaining.append(output_q.get_nowait())
                except queue.Empty:
                    pass
                stderr_tail = b"".join(remaining).decode(errors="replace")[-1000:]
                raise RuntimeError(
                    f"llama-server exited with code {self.server_process.returncode}: {stderr_tail}"
                )

            try:
                resp = requests.get(f"{self.base_url}/health", timeout=2)
                data = resp.json()
                status = data.get("status", "")
                if status == "ok":
                    print("llama-server is ready")
                    return
                if status == "loading model":
                    last_activity = time.monotonic()  # server is alive
            except (requests.ConnectionError, requests.Timeout):
                pass

            if time.monotonic() - last_activity > silence_timeout:
                raise RuntimeError(
                    f"llama-server silent for {silence_timeout}s with no HTTP response — assuming error"
                )

            time.sleep(1)

    def stop_server(self) -> None:
        if self.server_process and self.server_process.poll() is None:
            print("Stopping llama-server...")
            self.server_process.terminate()
            try:
                self.server_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.server_process.kill()
                self.server_process.wait(timeout=5)
            print("llama-server stopped")
        self.server_process = None

    # Image placeholder for llama.cpp's MTMD API
    MEDIA_MARKER = "<__media__>"

    def send_completion(
        self,
        prompt: str,
        image_path: str,
        output_length: int,
    ) -> dict:

        prompt_format = self.model_config.get("prompt_format", "{text}")
        if image_path and os.path.isfile(image_path):
            with open(image_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("utf-8")
            template = re.sub(
                r"<\|vision_start\|>.*?<\|vision_end\|>",
                self.MEDIA_MARKER,
                prompt_format,
            )
            full_prompt = {
                "prompt_string": template.format(text=prompt),
                "multimodal_data": [b64],
            }
        else:
            full_prompt = prompt_format.format(text=prompt)

        llamacpp_cfg = self.model_config.get("frameworks", {}).get("llamacpp", {})
        is_mtmd = isinstance(full_prompt, dict)
        if is_mtmd:
            stop_token_ids = llamacpp_cfg.get("stop_token_ids", [])
            logit_bias = [[tid, -100] for tid in stop_token_ids]
            payload = {
                "prompt": full_prompt,
                "n_predict": output_length,
                "temperature": 0,
                "cache_prompt": False,
                "logit_bias": logit_bias,
            }
        else:
            payload = {
                "prompt": full_prompt,
                "n_predict": output_length,
                "temperature": 0,
                "ignore_eos": True,
                "cache_prompt": False,
            }

        t0 = time.monotonic()
        resp = requests.post(
            f"{self.base_url}/completion",
            json=payload,
            timeout=600,
        )
        elapsed_s = time.monotonic() - t0
        resp.raise_for_status()
        data = resp.json()
        data["_elapsed_s"] = elapsed_s
        return data

    def get_server_metrics(self) -> dict:
        try:
            resp = requests.get(f"{self.base_url}/metrics", timeout=5)
            resp.raise_for_status()
            return {"raw": resp.text}
        except Exception:
            return {}

    def run_benchmark(
        self,
        model_key: str,
        input_length: int,
        output_length: int,
        num_runs: int,
        warmup_runs: int,
        **kwargs,
    ) -> FrameworkBenchmarkResult:
        from utility.prompt import build_exact_token_prompt
        from utility.metrics import calculate_statistics
        from utility.hardware import TegraPowerMonitor, tegrastats_available, gpu_memory_used_gb

        llamacpp_cfg = self.model_config.get("frameworks", {}).get("llamacpp", {})
        ngl = llamacpp_cfg.get("n_gpu_layers", 999)
        context_size = llamacpp_cfg.get("context_size", 8192)
        image_path = kwargs.get("image_path", "data/cat.jpg")
        model_name = self.model_config.get("model_name", model_key)

        print(f"Building text prompt of ~{input_length} tokens using {model_name} tokenizer")
        prompt_text = build_exact_token_prompt(model_name, input_length)

        baseline_gb = gpu_memory_used_gb()
        monitor = None
        try:
            self.start_server(model_key, context_size, ngl)

            print(f"Warming up for {warmup_runs} runs")
            for _ in range(warmup_runs):
                self.send_completion(prompt_text, image_path, output_length)

            if tegrastats_available():
                monitor = TegraPowerMonitor()
                monitor.start()

            print(f"Running benchmark for {num_runs} runs")
            all_timings = []
            for i in range(num_runs):
                try:
                    response = self.send_completion(prompt_text, image_path, output_length)
                    timings = self.extract_timings(response)
                    if not timings:
                        print(f"Run {i + 1}: no timings in response")
                        continue
                    all_timings.append(timings)
                    print(
                        f"Run {i + 1}: total={timings['total_ms']:.1f}ms | "
                        f"decode={timings.get('decode_tps', 0):.2f} tok/s"
                    )
                except requests.RequestException as e:
                    print(f"Run {i + 1}: request failed: {e}")
                    continue

        finally:
            if monitor:
                monitor.stop()
            self.stop_server()

        if not all_timings:
            return FrameworkBenchmarkResult(
                framework="llamacpp",
                model_key=model_key,
                input_length=input_length,
                output_length=output_length,
                metrics={},
                metadata={"error": "no timing data from llama-server"},
            )

        e2e_latencies = [t["total_ms"] / 1000 for t in all_timings]
        decode_tps_list = [t["decode_tps"] for t in all_timings if "decode_tps" in t]
        prefill_tps_list = [t["prefill_tps"] for t in all_timings if "prefill_tps" in t]

        lat_stats = calculate_statistics(e2e_latencies)
        metrics = {
            "e2e_latency": {
                "mean": lat_stats["mean"],
                "p95": lat_stats["p95"],
                "p99": lat_stats["p99"],
            },
        }
        if decode_tps_list:
            tps_stats = calculate_statistics(decode_tps_list)
            metrics["throughput_tps"] = {
                "mean": tps_stats["mean"],
                "p95": tps_stats["p95"],
                "p99": tps_stats["p99"],
            }
        if prefill_tps_list:
            pp_stats = calculate_statistics(prefill_tps_list)
            metrics["prefill_tps"] = {
                "mean": pp_stats["mean"],
                "p95": pp_stats["p95"],
                "p99": pp_stats["p99"],
            }
        if monitor:
            metrics["memory"] = monitor.memory_stats(baseline_gb)
            metrics["power"] = monitor.power_stats()

        return FrameworkBenchmarkResult(
            framework="llamacpp",
            model_key=model_key,
            input_length=input_length,
            output_length=output_length,
            metrics=metrics,
            framework_native=all_timings,
            metadata={
                "model": llamacpp_cfg.get("hf_model") or llamacpp_cfg.get("gguf_path"),
                "server_binary": self.framework_config.get("server_binary", "llama-server"),
                "context_size": context_size,
                "n_gpu_layers": ngl,
                "port": self.port,
            },
        )

    @staticmethod
    def extract_timings(response: dict) -> dict:
        timings = response.get("timings")
        if not timings:
            return {}

        prompt_ms = timings.get("prompt_ms", 0)
        predicted_ms = timings.get("predicted_ms", 0)
        return {
            "prefill_ms": prompt_ms,
            "prefill_tps": timings.get("prompt_per_second", 0),
            "decode_ms": predicted_ms,
            "decode_tps": timings.get("predicted_per_second", 0),
            "total_ms": prompt_ms + predicted_ms,
            "prompt_tokens": timings.get("prompt_n", 0),
            "predicted_tokens": timings.get("predicted_n", 0),
        }
