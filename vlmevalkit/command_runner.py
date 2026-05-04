import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Union
from vlmevalkit.server import VLLMServer
import os
import yaml

def resolve_vlmevalkit_dir() -> str:
    env = os.environ.get("VLMEVALKIT_DIR")
    if env:
        return env
    try:
        with open(os.path.join(os.path.dirname(__file__), "../config/default.yaml"), 'r') as f:
            cfg = yaml.safe_load(f) or {}
        path = (cfg.get("paths") or {}).get("vlmevalkit")
        if path:
            return path
    except Exception:
        p
        ass
    return "/home/nvidia/Downloads/evalkitupdate/VLMEvalKit"


VLMEVALKIT_DIR = resolve_vlmevalkit_dir()


def load_benchmark_model_map() -> dict:
    try:
        with open(os.path.join(os.path.dirname(__file__), "../config/benchmark_models.yaml"), 'r') as f:
            return yaml.safe_load(f).get("models", {})
    except Exception:
        return {}

def resolve_gpu_mem_util(model_name: str) -> float:
    for config in load_benchmark_model_map().values():
        if config.get("model_name") == model_name:
            return config.get("engine_args", {}).get("gpu_memory_utilization", 0.9)
    return 0.9

def resolve_hf_overrides(model_name: str) -> Optional[dict]:
    for config in load_benchmark_model_map().values():
        if config.get("model_name") == model_name:
            return config.get("engine_args", {}).get("hf_overrides")
    return None

def resolve_max_model_len(model_name: str) -> Optional[int]:
    for config in load_benchmark_model_map().values():
        if config.get("model_name") == model_name:
            return config.get("engine_args", {}).get("max_model_len")
    return None

def resolve_max_num_batched_tokens(model_name: str) -> Optional[int]:
    for config in load_benchmark_model_map().values():
        if config.get("model_name") == model_name:
            return config.get("engine_args", {}).get("max_num_batched_tokens")
    return None

def resolve_max_num_seqs(model_name: str) -> Optional[int]:
    for config in load_benchmark_model_map().values():
        if config.get("model_name") == model_name:
            return config.get("engine_args", {}).get("max_num_seqs")
    return None

def resolve_chat_template_kwargs(model_name: str) -> Optional[dict]:
    for config in load_benchmark_model_map().values():
        if config.get("model_name") == model_name:
            return config.get("chat_template_kwargs")
    return None

def resolve_chat_template(model_name: str) -> Optional[str]:
    project_root = os.path.join(os.path.dirname(__file__), "..")
    for config in load_benchmark_model_map().values():
        if config.get("model_name") == model_name:
            template = config.get("chat_template")
            if template and not os.path.isabs(template):
                template = os.path.abspath(os.path.join(project_root, template))
            return template
    return None

"""
Arguments

    --data (list[str]): Set the dataset names that are supported in VLMEvalKit (names can be found in the codebase README).
    --model (list[str]): Set the VLM names that are supported in VLMEvalKit (defined in supported_VLM in vlmeval/config.py).
    --mode (str, default to 'all', choices are ['all', 'infer']): When mode set to "all", will perform both inference and evaluation; when set to "infer", will only perform the inference.
    --api-nproc (int, default to 4): The number of threads for OpenAI API calling.
    --work-dir (str, default to '.'): The directory to save evaluation results.


# IDEFICS-80B-Instruct on MMBench_DEV_EN, MME, and SEEDBench_IMG, Inference and Evalution
python run.py --data MMBench_DEV_EN MME SEEDBench_IMG --model idefics_80b_instruct --verbose
# IDEFICS-80B-Instruct on MMBench_DEV_EN, MME, and SEEDBench_IMG, Inference only
python run.py --data MMBench_DEV_EN MME SEEDBench_IMG --model idefics_80b_instruct --verbose --mode infer

"""

class VLMEvalKitRunner:
    def __init__(
        self,
        data: Union[str, List[str]],
        model: Union[str, List[str]],
        mode: Optional[str] = None,
        api_nproc: Optional[int] = None,
        work_dir: Optional[str] = None,
        verbose: bool = False,
        quantization: Optional[str] = None,
        exec_mode: str = "Subprocess",
        limit: Optional[int] = None,
        system_prompt: Optional[str] = None,
        port: int = 8000,
        retry: Optional[int] = None,
        timeout: Optional[int] = None,
        reuse: bool = False,
        max_tokens: Optional[int] = None,
    ):
        self.data = [data] if isinstance(data, str) else data
        self.model = [model] if isinstance(model, str) else model
        self.mode = mode
        self.api_nproc = api_nproc
        self.work_dir = work_dir
        self.verbose = verbose
        self.quantization = quantization
        self.exec_mode = exec_mode
        self.limit = limit
        self.system_prompt = system_prompt
        self.port = port
        self.retry = retry
        self.timeout = timeout
        self.reuse = reuse
        self.max_tokens = max_tokens

    def execute(self):
        results = {}
        for model_name in self.model:
            print(f"Running evaluation for model: {model_name}")
            try:
                if self.exec_mode == "Subprocess":
                    self.execute_subprocess(model_name)
                    results[model_name] = None
                elif self.exec_mode == "API":
                    results[model_name] = self.execute_api(model_name)
                print(f"Successfully finished evaluation for model: {model_name}")
            except Exception as e:
                print(f"Evaluation failed for model {model_name}: {e}")
                results[model_name] = None

            print(f"Clearing caches after {model_name}")
            os.system('sudo sysctl -w vm.drop_caches=3')
        return results

    def execute_subprocess(self, model_name: str):
        command = [sys.executable, os.path.join(VLMEVALKIT_DIR, "run.py")]

        if self.data:
            command.extend(["--data", *self.data])
        
        # assume hf repo name format
        if "/" in model_name:
            model_arg = model_name.split("/")[-1]
        else:
            model_arg = model_name

        command.extend(["--model", model_arg])

        if self.mode:
            command.extend(["--mode", self.mode])
        if self.api_nproc is not None:
            command.extend(["--api-nproc", str(self.api_nproc)])
        if self.work_dir:
            command.extend(["--work-dir", self.work_dir])
        if self.limit is not None:
            command.extend(["--limit", str(self.limit)])
        if self.verbose:
            command.append("--verbose")

        print(f"Executing command: {' '.join(command)}", flush=True)
        env = os.environ.copy()
        if not self.verbose:
            env["PYTHONWARNINGS"] = "ignore"
            env["VLLM_CONFIGURE_LOGGING"] = "0"
        subprocess.run(
            command,
            check=True,
            text=True,
            stderr=None if self.verbose else subprocess.DEVNULL,
            env=env,
        )
        print("Command success")

    def execute_api(self, model_name: str):
        if self.system_prompt:
            print(f"--system-prompt is not supported with run_api.py and will be ignored")

        gpu_mem_util = resolve_gpu_mem_util(model_name)
        hf_overrides = resolve_hf_overrides(model_name)
        max_model_len = resolve_max_model_len(model_name)
        max_num_batched_tokens = resolve_max_num_batched_tokens(model_name)
        max_num_seqs = resolve_max_num_seqs(model_name)
        chat_template_kwargs = resolve_chat_template_kwargs(model_name)
        chat_template = resolve_chat_template(model_name)
        print(f"Using gpu_memory_utilization={gpu_mem_util} for {model_name}")
        print(f"Using max_model_len={max_model_len} for {model_name}")
        if max_num_batched_tokens:
            print(f"Using max_num_batched_tokens={max_num_batched_tokens} for {model_name}")
        if max_num_seqs:
            print(f"Using max_num_seqs={max_num_seqs} for {model_name}")
        if hf_overrides:
            print(f"Using hf_overrides={hf_overrides} for {model_name}")
        if chat_template_kwargs:
            print(f"Using chat_template_kwargs={chat_template_kwargs} for {model_name}")
        if chat_template:
            print(f"Using chat_template={chat_template} for {model_name}")
        with VLLMServer(model=model_name, port=self.port, quantization=self.quantization, work_dir=self.work_dir, verbose=self.verbose, gpu_memory_utilization=gpu_mem_util, hf_overrides=hf_overrides, max_model_len=max_model_len, max_num_batched_tokens=max_num_batched_tokens, max_num_seqs=max_num_seqs, chat_template_kwargs=chat_template_kwargs, chat_template=chat_template):
            run_api_path = os.path.join(VLMEVALKIT_DIR, "run_api.py")
            command = [sys.executable, run_api_path]
            command.extend(["--model", model_name])
            command.extend(["--base-url", f"http://localhost:{self.port}/v1"])
            command.extend(["--key", "EMPTY"])
            command.extend(["--data", *self.data])

            if self.mode:
                command.extend(["--mode", self.mode])
            if self.work_dir:
                command.extend(["--work-dir", self.work_dir])
            if self.api_nproc is not None:
                command.extend(["--api-nproc", str(self.api_nproc)])
            if self.retry is not None:
                command.extend(["--retry", str(self.retry)])
            if self.timeout is not None:
                command.extend(["--timeout", str(self.timeout)])
            if self.max_tokens is not None:
                command.extend(["--max-tokens", str(self.max_tokens)])
            if self.reuse:
                command.append("--reuse")
            if self.verbose:
                command.append("--verbose")

            print(f"Executing command: {' '.join(command)}", flush=True)
            env = os.environ.copy()
            if not self.verbose:
                env["PYTHONWARNINGS"] = "ignore"
                env["VLLM_CONFIGURE_LOGGING"] = "0"

            subprocess.run(
                command, check=True, text=True,
                stderr=None if self.verbose else subprocess.DEVNULL,
                env=env,
            )
            print(f"VLMEvalKit API evaluation completed. Results saved to {self.work_dir}")


    def post_extract(self, use_embedding_fallback: bool = True, relaxed_numeric: bool = False, circular_eval: Optional[bool] = None) -> List:
        from extraction.pipeline import extract_from_workdir

        if not self.work_dir:
            print("Warning: post_extract called but work_dir is not set.")
            return []

        reports = []
        for model_name in self.model:
            model_work_dir = Path(self.work_dir) / model_name
            if not model_work_dir.exists():
                sanitized = model_name.replace("/", "--")
                model_work_dir = Path(self.work_dir) / sanitized
            if not model_work_dir.exists():
                model_work_dir = Path(self.work_dir)
            try:
                model_reports = extract_from_workdir(
                    model_work_dir,
                    model_name,
                    datasets=self.data,
                    use_embedding_fallback=use_embedding_fallback,
                    verbose=self.verbose,
                    relaxed_numeric=relaxed_numeric,
                    circular_eval=circular_eval,
                )
                reports.extend(model_reports)
            except Exception as e:
                print(f"Warning: extraction failed for {model_name}: {e}")
        return reports


if __name__ == "__main__":
    runner = VLMEvalKitRunner(
        data="ChartQA_TEST", model="Qwen2-VL-7B-Instruct", verbose=True
    )
    runner.execute()
