import time
import socket
import contextlib
import subprocess
import sys
from typing import Optional
import json
import os


class VLLMServer:
    def __init__(self, model: str, port: int = 8000, quantization: Optional[str] = None, work_dir: Optional[str] = None, verbose: bool = False, gpu_memory_utilization: float = 0.9, hf_overrides: Optional[dict] = None, max_model_len: Optional[int] = None, max_num_batched_tokens: Optional[int] = None, max_num_seqs: Optional[int] = None, chat_template_kwargs: Optional[dict] = None, chat_template: Optional[str] = None):
        self.model = model
        self.port = port
        self.host = "localhost"
        self.process = None
        self.quantization = quantization
        self.work_dir = work_dir if work_dir else "."
        self.verbose = verbose
        self.gpu_memory_utilization = gpu_memory_utilization
        self.hf_overrides = hf_overrides
        self.max_model_len = max_model_len
        self.max_num_batched_tokens = max_num_batched_tokens
        self.max_num_seqs = max_num_seqs
        self.chat_template_kwargs = chat_template_kwargs
        self.chat_template = chat_template

    def start(self):
        command = [
            sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            self.model,
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--dtype",
            "auto",
            "--gpu-memory-utilization",
            str(self.gpu_memory_utilization),
            "--trust-remote-code",
            "--served-model-name",
            self.model,
        ]
        if self.max_model_len is not None:
            command.extend(["--max-model-len", str(self.max_model_len)])
        if self.max_num_batched_tokens is not None:
            command.extend(["--max-num-batched-tokens", str(self.max_num_batched_tokens)])
        if self.max_num_seqs is not None:
            command.extend(["--max-num-seqs", str(self.max_num_seqs)])
        if self.quantization:
            command.extend(["--quantization", self.quantization])
        if self.hf_overrides:
            command.extend(["--hf-overrides", json.dumps(self.hf_overrides)])
        if self.chat_template_kwargs:
            command.extend(["--default-chat-template-kwargs", json.dumps(self.chat_template_kwargs)])
        if self.chat_template:
            command.extend(["--chat-template", self.chat_template])

        env = os.environ.copy()
        if not self.verbose:
            env["VLLM_CONFIGURE_LOGGING"] = "0"
        self.process = subprocess.Popen(
            command, stdout=sys.stdout, stderr=sys.stderr, env=env
        )

        print(f"vLLM server starting, PID: {self.process.pid}...")
        self.wait_until_ready()
        print("vLLM server started")

    def wait_until_ready(self, poll_interval: int = 2):
        while True:
            ret = self.process.poll()
            if ret is not None:
                raise RuntimeError(
                    f"vLLM server process exited with code {ret} before becoming ready"
                )
            with contextlib.suppress(OSError):
                with socket.create_connection((self.host, self.port), timeout=1):
                    return
            time.sleep(poll_interval)

    def stop(self):
        if self.process:
            print(f"Stopping vLLM server, PID: {self.process.pid}...")
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
                print("vLLM server stopped")
            except subprocess.TimeoutExpired:
                print("Server did not terminate, killing")
                self.process.kill()
            self.process = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            import requests
            response = requests.get(f"http://localhost:{self.port}/metrics")
            if response.status_code==200:
                try:
                    relevant_metrics = [
                        "vllm:e2e_request_latency_seconds",
                        "vllm:time_to_first_token_seconds",
                        "vllm:inter_token_latency_seconds",
                        "vllm:prompt_tokens",
                        "vllm:generation_tokens",
                        "vllm:num_requests_running"
                    ]

                    os.makedirs(self.work_dir, exist_ok=True)
                    metrics_file = os.path.join(self.work_dir, "vllm_metrics.txt")

                    filtered_text = ""
                    for line in response.text.splitlines():
                        if any(metric in line for metric in relevant_metrics):
                            filtered_text += line + "\n"

                    with open(metrics_file, "w") as f:
                        f.write(filtered_text)
                    print(f"Metrics saved to {metrics_file}")
                except Exception as e:
                    print(e)
                    print(response.text)
            else:
                print(f"Failed to fetch metrics. Status code: {response.status_code}")
        except Exception as e:
            print(f"Get metrics failed: {e}")
        self.stop()
