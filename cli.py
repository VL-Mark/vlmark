import click
import yaml
from pathlib import Path
import json
from rich.console import Console
from rich.table import Table
import os
import sys
import logging
from datetime import datetime

verbose = '-v' in sys.argv or '--verbose' in sys.argv

if not verbose:
    os.environ["VLLM_CONFIGURE_LOGGING"] = "0"
    logging.getLogger("vllm").setLevel(logging.ERROR)

from models.loader import create_model
from benchmarking.latency import LatencyBenchmark
from benchmarking.throughput import ThroughputBenchmark
from benchmarking.memory import MemoryBenchmark
from benchmarking.mmbench import MMBenchBenchmark
from benchmarking.combined import run_inference_benchmark
from data.dataset import BenchmarkDataset, MMBenchDataset
from utility.sys import print_sys_info
from utility.logger import setup_logger
from vlmevalkit.command_runner import VLMEvalKitRunner

console = Console()


def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def resolve_model_config(model_key: str, models_config: dict) -> dict | None:
    model_map = models_config.get('models', {})
    config = model_map.get(model_key)
    if config:
        return config

    best_config, best_len = None, 0
    for entry in model_map.values():
        if not entry.get("enabled", False):
            continue
        family = entry.get("family", "")
        if model_key.lower().startswith(family.lower()) and len(family) > best_len:
            best_config, best_len = entry, len(family)

    if best_config:
        matched = best_config.copy()
        matched["model_name"] = model_key
        return matched

    return None

def save_results(result, output_dir: Path) -> None:
    if not result:
        return
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / f"{result.model_name}_{result.benchmark_name}_{result.timestamp}.json"
    with open(json_path, 'w') as f:
        json.dump(result.to_dict(), f, indent=2)

    console.print(f"Result saved to: {json_path}")


@click.group()
def cli():
    pass


@cli.command()
@click.option('--model', '-m', multiple=True, required=True, help='Model(s) to benchmark')
@click.option('--benchmark', '-b', default='latency',
              type=click.Choice(['latency', 'throughput', 'memory', 'mmbench', 'all']),
              help='Benchmark')
@click.option('--implementation', '-i', default='transformers',
              type=click.Choice(['transformers', 'vllm']),
              help='Inference implementation to use')
@click.option('--num-runs', '-n', default=50, help='Number of runs')
@click.option('--output', '-o', default='./results', help='Output dir')
@click.option('--verbose', '-v', is_flag=True, help='Verbose output')
@click.option('--quantization', '-q', default=None, help='Quantization method (vllm only)')
def benchmark(model, benchmark, implementation, num_runs, output, verbose, quantization):

    logger = setup_logger('vlm_bench', level='DEBUG' if verbose else 'INFO')
    print_sys_info()

    models_config = load_config('config/models.yaml')
    benchmarks_config = load_config('config/benchmarking.yaml')

    benchmarks_to_run = []
    if benchmark == 'all':
        benchmarks_to_run = ['latency', 'throughput', 'memory']
    else:
        benchmarks_to_run = [benchmark]

    dataset = None
    if 'mmbench' in benchmarks_to_run:
        console.print("Loading MMBench dataset...")
        dataset_path = benchmarks_config['benchmarks']['mmbench']['dataset_path']
        dataset = MMBenchDataset(data_source=dataset_path)
        dataset.load()
    elif any(b in benchmarks_to_run for b in ['latency', 'throughput', 'memory']):
        console.print("Loading test dataset...")
        dataset = BenchmarkDataset(data_source="coco")
        dataset.load(num_samples=100)

    for model_name in model:
        console.print(f"\nProcessing model: {model_name}")

        if model_name not in models_config['models']:
            console.print(f"Model '{model_name}' not in config")
            continue

        console.print("Loading model...")
        model_config = models_config['models'][model_name]
        vlm = create_model(model_name, model_config, inference_implementation=implementation, quantization=quantization)
        vlm.load()
        console.print("Model loaded")

        for bench_name in benchmarks_to_run:
            bench_config = benchmarks_config['benchmarks'].get(bench_name, {}).copy()
            bench_config['num_runs'] = num_runs

            bench = None
            if bench_name == 'latency':
                bench = LatencyBenchmark(bench_config)
            elif bench_name == 'throughput':
                bench = ThroughputBenchmark(bench_config)
            elif bench_name == 'memory':
                bench = MemoryBenchmark(bench_config)
            elif bench_name == 'mmbench':
                bench = MMBenchBenchmark(bench_config)

            if bench:
                result = bench.run(vlm, dataset)
                save_results(result, Path(output))

        del vlm
        os.system('sudo sysctl -w vm.drop_caches=3')


@cli.command()
@click.option('--model', '-m', required=True, help='Model to benchmark (e.g., "blip-2")')
@click.option('--gpu-mem-util', type=float, default=None, help='GPU memory utilization (overrides YAML; default falls back to per-model engine_args, then 0.9)')
@click.option('--input-length', type=int, default=512, help='Desired input length')
@click.option('--output-length', type=int, default=128, help='Desired output length')
@click.option('--runs', type=int, default=10, help='Number of runs')
@click.option('--warmup-runs', type=int, default=2, help='Number of warmup runs')
@click.option('--image', default='data/cat.jpg', help='Path to input image for benchmarking')
@click.option('--enable-prefix-caching', is_flag=True, default=False, help='Enable vLLM prefix caching (reuses KV-cache for identical prompt prefixes)')
@click.option('--image-token-buffer', type=int, default=1024, help='Extra token budget for image tokens on top of input length')
@click.option('--verbose', '-v', is_flag=True, help='Verbose output')
@click.option('--quantization', '-q', default=None, help='Quantization method (e.g. bitsandbytes, awq, gptq)')
@click.option('--output', '-o', default=None, help='Output directory to save results (optional)')
@click.option('--no-image', is_flag=True, default=False, help='Run text-only benchmark without image (total input = input-length exactly)')
def vllm_benchmark(model, gpu_mem_util, input_length, output_length, runs, warmup_runs, enable_prefix_caching, image_token_buffer, image, verbose, quantization, output, no_image):
    if not verbose:
        logging.getLogger("vllm").setLevel(logging.ERROR)
    result = run_inference_benchmark(model, gpu_mem_util, input_length, output_length, runs, warmup_runs, verbose, display_results=True, image_path=image, enable_prefix_caching=enable_prefix_caching, image_token_buffer=image_token_buffer, quantization=quantization, no_image=no_image)
    if output and result:
        output_path = Path(output)
        output_path.mkdir(parents=True, exist_ok=True)
        json_path = output_path / f"{model}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(json_path, 'w') as f:
            json.dump(result, f, indent=2)
        console.print(f"Result saved to: {json_path}")


@cli.command()
@click.option('--model', '-m', multiple=True, required=True, help='Model(s) to benchmark')
@click.option('--run-vllm-bench', is_flag=True, help='Run VLLM performance benchmark')
@click.option('--vlmeval-data', '-d', multiple=True, help='VLMEval datasets to run (e.g., MMBench_DEV_EN)')
@click.option('--output', '-o', default='./results', help='Output directory for results')
@click.option('--verbose', '-v', is_flag=True, help='Verbose output')
@click.option('--quantization', '-q', default=None, help='Quantization method (vllm only)')
@click.option('--vllm-gpu-mem-util', type=float, default=None, help='GPU memory utilization for vLLM benchmark (overrides YAML; default falls back to per-model engine_args, then 0.9)')
@click.option('--vllm-input-length', type=int, default=512, help='Desired input length for VLLM benchmark')
@click.option('--vllm-output-length', type=int, default=128, help='Desired output length for VLLM benchmark')
@click.option('--vllm-runs', type=int, default=10, help='Number of runs for VLLM benchmark')
@click.option('--vllm-warmup-runs', type=int, default=2, help='Number of warmup runs for VLLM benchmark')
@click.option('--vllm-image', default='data/cat.jpg', help='Path to input image for VLLM benchmark')
@click.option('--vllm-enable-prefix-caching', is_flag=True, default=False, help='Enable vLLM prefix caching for VLLM benchmark')
@click.option('--vllm-image-token-buffer', type=int, default=1024, help='Extra token budget for image tokens on top of input length')
@click.option('--vllm-max-model-len', type=int, default=None, help='Override max_model_len for vLLM (limits KV cache context; required for large models with long HF context windows)')
@click.option('--vllm-no-image', is_flag=True, default=False, help='Run text-only vLLM benchmark without image (total input = input-length exactly)')
@click.option('--vlmeval-mode', default='all', type=click.Choice(['all', 'infer']), help='VLMEval mode: all (infer+eval) or infer (only inference)')
@click.option('--vlmeval-nproc', default=4, help='Number of threads for VLMEval API calling')
@click.option('--vlmeval-exec-mode', default='API', type=click.Choice(['Subprocess', 'API']), help='VLMEval execution mode')
@click.option('--vlmeval-limit', type=int, default=None, help='Limit number of samples for VLMEval')
@click.option('--vlmeval-port', type=int, default=8000, help='Port for vLLM server in VLMEval API mode')
@click.option('--vlmeval-retry', type=int, default=None, help='Number of retries for failed VLMEval API requests')
@click.option('--vlmeval-timeout', type=int, default=None, help='Timeout in seconds for a single VLMEval API request')
@click.option('--vlmeval-reuse', is_flag=True, default=False, help='Reuse existing VLMEval prediction files')
@click.option('--vlmeval-max-tokens', type=int, default=None, help='Max tokens for VLMEval model generation')
@click.option('--vlmeval-relaxed-numeric', is_flag=True, default=False, help='Allow 5% tolerance for numeric answers instead of exact match')
@click.option('--vlmeval-circular-eval', is_flag=True, default=None, help='Force circular accuracy evaluation (auto-detected by default)')
def run(model, run_vllm_bench, vlmeval_data, output, verbose, quantization,
        vllm_gpu_mem_util, vllm_input_length, vllm_output_length, vllm_runs, vllm_warmup_runs, vllm_image,
        vllm_enable_prefix_caching, vllm_image_token_buffer, vllm_max_model_len, vllm_no_image,
        vlmeval_mode, vlmeval_nproc, vlmeval_exec_mode, vlmeval_limit, vlmeval_port,
        vlmeval_retry, vlmeval_timeout, vlmeval_reuse, vlmeval_max_tokens,
        vlmeval_relaxed_numeric, vlmeval_circular_eval):

    logger = setup_logger('vlm_bench', level='DEBUG' if verbose else 'INFO')
    print_sys_info()

    output_path = Path(output)
    output_path.mkdir(parents=True, exist_ok=True)

    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    all_model_summaries = []

    for model_name in model:
        console.print(f"Running combined benchmarks for {model_name}")
        model_name_sanitized = model_name.replace("/", "--")
        model_summary = {
            "model": model_name,
            "timestamp": datetime.now().isoformat(),
            "vllm_performance": None,
            "vlmeval": None,
        }

        if run_vllm_bench:
            console.print(f"Starting VLLM performance benchmark for {model_name}")
            vllm_results = run_inference_benchmark(
                model_key=model_name,
                gpu_mem_util=vllm_gpu_mem_util,
                desired_input_length=vllm_input_length,
                output_len=vllm_output_length,
                run_amount=vllm_runs,
                warmup_run_amount=vllm_warmup_runs,
                enable_vllm_logging=verbose,
                display_results=False,
                image_path=vllm_image,
                enable_prefix_caching=vllm_enable_prefix_caching,
                image_token_buffer=vllm_image_token_buffer,
                max_model_len=vllm_max_model_len,
                no_image=vllm_no_image,
            )
            if vllm_results:
                model_summary["vllm_performance"] = vllm_results["manual_stats"]
                vllm_output_dir = output_path / model_name / "vllm_performance"
                vllm_output_dir.mkdir(parents=True, exist_ok=True)
                json_path = vllm_output_dir / f"{model_name_sanitized}_vllm_performance_{run_timestamp}.json"
                with open(json_path, 'w') as f:
                    json.dump(vllm_results, f, indent=2)
                console.print(f"VLLM performance results saved to: {json_path}")
            else:
                console.print(f"VLLM performance benchmark failed for {model_name}.")
            os.system('sudo sysctl -w vm.drop_caches=3')

        if vlmeval_data:
            console.print(f"Starting VLMEval benchmarks for {model_name} on datasets: {', '.join(vlmeval_data)}")
            vlmeval_work_dir = output_path / model_name / "vlmeval"
            vlmeval_work_dir.mkdir(parents=True, exist_ok=True)

            runner = VLMEvalKitRunner(
                data=list(vlmeval_data),
                model=[model_name],
                mode=vlmeval_mode,
                api_nproc=vlmeval_nproc,
                work_dir=str(vlmeval_work_dir),
                verbose=verbose,
                quantization=quantization,
                exec_mode=vlmeval_exec_mode,
                limit=vlmeval_limit,
                port=vlmeval_port,
                retry=vlmeval_retry,
                timeout=vlmeval_timeout,
                reuse=vlmeval_reuse,
                max_tokens=vlmeval_max_tokens,
            )
            try:
                runner.execute()
                model_summary["vlmeval"] = str(vlmeval_work_dir)
                console.print(f"VLMEvalKit execution completed successfully for {model_name}. Results in {vlmeval_work_dir}")

                console.print(f"Running answer extraction on VLMEvalKit predictions for {model_name}...")
                try:
                    reports = runner.post_extract(
                        relaxed_numeric=vlmeval_relaxed_numeric,
                        circular_eval=vlmeval_circular_eval,
                    )
                    extraction_summaries = []
                    for report in reports:
                        report_path = vlmeval_work_dir / f"extraction_{report.dataset_name}.json"
                        with open(report_path, 'w') as f:
                            json.dump(report.to_dict(), f, indent=2)
                        summary = report.summary
                        acc_str = f"accuracy={summary.accuracy:.4f}"
                        if summary.circular_accuracy is not None:
                            acc_str += f" circular={summary.circular_accuracy:.4f} ({summary.total_groups} groups)"
                        console.print(
                            f"  [{report.dataset_name}] {acc_str} "
                            f"precision_est={summary.parser_precision_estimate:.4f}"
                        )
                        extraction_summaries.append(summary.to_dict())
                    model_summary["extraction"] = extraction_summaries
                except Exception as e:
                    console.print(f"Warning: answer extraction failed for {model_name}: {e}")
            except Exception as e:
                console.print(f"VLMEvalKit execution failed for {model_name}: {e}")
            os.system('sudo sysctl -w vm.drop_caches=3')

        model_summary_path = output_path / model_name / f"summary_{model_name_sanitized}_{run_timestamp}.json"
        (output_path / model_name).mkdir(parents=True, exist_ok=True)
        with open(model_summary_path, 'w') as f:
            json.dump(model_summary, f, indent=2)
        console.print(f"Model summary saved to {model_summary_path}")

        all_model_summaries.append(model_summary)

    comparison_path = output_path / f"run_comparison_{run_timestamp}.json"
    with open(comparison_path, 'w') as f:
        json.dump({
            "timestamp": run_timestamp,
            "models": all_model_summaries,
        }, f, indent=2)
    console.print(f"Multi-model comparison saved to {comparison_path}")

    console.print("All combined benchmarks completed.")


@cli.command()
@click.option('--data', '-d', multiple=True, required=False, help='Dataset to benchmark (MMBench_DEV_EN)')
@click.option('--model', '-m', multiple=True, required=False, help='Model to benchmark')
@click.option('--config', '-c', default=None, help='Config file path')
@click.option('--mode', default='all', type=click.Choice(['all', 'infer']), help='Mode: all (infer+eval) or infer (only inference)')
@click.option('--nproc', default=4, help='Number of threads')
@click.option('--work-dir', default='results', help='Work directory')
@click.option('--verbose', '-v', is_flag=True, help='Verbose output')
@click.option('--quantization', '-q', default=None, help='Quantization method (vllm only)')
@click.option('--exec_mode', '-e', default='API', type=click.Choice(['Subprocess', 'API']), help='Execution mode')
@click.option('--limit', type=int, default=None, help='Limit number of samples')
@click.option('--system-prompt', '-s', default=None, help='System prompt for API mode (default: none, uses benchmark built-in prompts)')
@click.option('--port', type=int, default=8000, help='Port for vLLM server in API mode')
@click.option('--retry', type=int, default=None, help='Number of retries for failed API requests')
@click.option('--timeout', type=int, default=None, help='Timeout in seconds for a single API request')
@click.option('--reuse', is_flag=True, default=False, help='Reuse existing prediction files from previous runs')
@click.option('--max-tokens', type=int, default=None, help='Max tokens for model generation')
@click.option('--relaxed-numeric', is_flag=True, default=False, help='Allow 5% tolerance for numeric answers instead of exact match')
@click.option('--circular-eval', is_flag=True, default=None, help='Force circular accuracy evaluation (auto-detected by default)')
def vlmeval(data, model, config, mode, nproc, work_dir, verbose, quantization, exec_mode, limit, system_prompt, port, retry, timeout, reuse, max_tokens, relaxed_numeric, circular_eval):
    if config:
        try:
            config_data = load_config(config)
            if not data and 'data' in config_data:
                data = config_data['data']
            if not model and 'models' in config_data:
                model = config_data['models']
        except Exception as e:
            print(f"Error loading config file: {e}")
            return

    if not data:
        print("No dataset specified. Use --data or provide in config file")
        return
    if not model:
        print("No model specified. Use --model or provide in config file")
        return

    print(f"Running VLMEvalKit with data={data}, model={model}")

    runner = VLMEvalKitRunner(
        data=list(data),
        model=list(model),
        mode=mode,
        api_nproc=nproc,
        work_dir=work_dir,
        verbose=verbose,
        quantization=quantization,
        exec_mode=exec_mode,
        limit=limit,
        system_prompt=system_prompt,
        port=port,
        retry=retry,
        timeout=timeout,
        reuse=reuse,
        max_tokens=max_tokens,
    )

    try:
        runner.execute()
        console.print("VLMEvalKit execution completed successfully")

        console.print("Running answer extraction on VLMEvalKit predictions...")
        try:
            reports = runner.post_extract(relaxed_numeric=relaxed_numeric, circular_eval=circular_eval)
            for report in reports:
                report_path = Path(work_dir) / f"extraction_{report.dataset_name}_{report.model_id.replace('/', '--')}.json"
                with open(report_path, 'w') as f:
                    json.dump(report.to_dict(), f, indent=2)
                summary = report.summary
                acc_str = f"accuracy={summary.accuracy:.4f}"
                if summary.circular_accuracy is not None:
                    acc_str += f" circular={summary.circular_accuracy:.4f} ({summary.total_groups} groups)"
                console.print(
                    f"  [{report.dataset_name} / {report.model_id}] "
                    f"{acc_str} "
                    f"precision_est={summary.parser_precision_estimate:.4f}"
                )
        except Exception as e:
            console.print(f"Warning: answer extraction failed: {e}")

        os.system('sudo sysctl -w vm.drop_caches=3')
    except Exception as e:
        console.print(f"VLMEvalKit execution failed: {e}")

@cli.command()
@click.option('--model', '-m', required=True, help='Model key (e.g., "qwen2_5_vl")')
@click.option('--framework', '-f', required=True,
              type=click.Choice(['vllm', 'llamacpp', 'vllm_container']),
              help='Framework to benchmark')
@click.option('--input-length', type=int, default=512, help='Desired input length in tokens')
@click.option('--output-length', type=int, default=128, help='Desired output length in tokens')
@click.option('--runs', type=int, default=10, help='Number of benchmark runs')
@click.option('--warmup-runs', type=int, default=2, help='Number of warmup runs')
@click.option('--image', default='data/cat.jpg', help='Path to input image')
@click.option('--output', '-o', default='./results', help='Output directory')
@click.option('--verbose', '-v', is_flag=True, help='Verbose output')
def framework_benchmark(model, framework, input_length, output_length, runs, warmup_runs, image, output, verbose):
    from frameworks.base import FrameworkRunner, FrameworkBenchmarkResult
    from frameworks.vllm_runner import VLLMRunner
    from frameworks.llamacpp_runner import LlamaCppRunner
    from frameworks.vllm_container_runner import VLLMContainerRunner

    runners = {
        "vllm": VLLMRunner,
        "llamacpp": LlamaCppRunner,
        "vllm_container": VLLMContainerRunner,
    }

    frameworks_config = load_config('config/frameworks.yaml')
    models_config = load_config('config/benchmark_models.yaml')

    model_config = resolve_model_config(model, models_config)
    if not model_config:
        console.print(f"Model {model} not found in benchmark_models.yaml")
        return

    fw_config = frameworks_config.get('frameworks', {}).get(framework, {})
    runner_cls = runners.get(framework)
    if not runner_cls:
        console.print(f"Unknown framework: {framework}")
        return

    runner = runner_cls(fw_config, model_config)

    if not runner.check_available():
        console.print(f"Framework {framework} is not available on this system")
        return

    console.print(f"Running {framework} benchmark for {model}")
    result = runner.run_benchmark(
        model_key=model,
        input_length=input_length,
        output_length=output_length,
        num_runs=runs,
        warmup_runs=warmup_runs,
        image_path=image,
    )

    from utility.reporting import display_benchmark_results
    if result.metrics:
        from utility.reporting import display_framework_comparison
        display_framework_comparison([result])
    else:
        console.print(f"Benchmark failed: {result.metadata}")

    output_path = Path(output)
    output_path.mkdir(parents=True, exist_ok=True)
    model_sanitized = model.replace("/", "--")
    json_path = output_path / f"{model_sanitized}_{framework}_{result.timestamp.replace(':', '-')}.json"
    with open(json_path, 'w') as f:
        json.dump(result.to_dict(), f, indent=2)
    console.print(f"Results saved to {json_path}")


@cli.command()
@click.option('--model', '-m', required=True, help='Model key (e.g., "qwen2_5_vl")')
@click.option('--framework', '-f', multiple=True, required=True,
              type=click.Choice(['vllm', 'llamacpp', 'vllm_container']),
              help='Frameworks to compare (specify multiple)')
@click.option('--input-length', type=int, default=512, help='Desired input length in tokens')
@click.option('--output-length', type=int, default=128, help='Desired output length in tokens')
@click.option('--runs', type=int, default=10, help='Number of benchmark runs')
@click.option('--warmup-runs', type=int, default=2, help='Number of warmup runs')
@click.option('--image', default='data/cat.jpg', help='Path to input image')
@click.option('--output', '-o', default='./results', help='Output directory')
@click.option('--verbose', '-v', is_flag=True, help='Verbose output')
def compare(model, framework, input_length, output_length, runs, warmup_runs, image, output, verbose):
    from frameworks.base import FrameworkRunner, FrameworkBenchmarkResult
    from frameworks.vllm_runner import VLLMRunner
    from frameworks.llamacpp_runner import LlamaCppRunner
    from frameworks.vllm_container_runner import VLLMContainerRunner

    runners = {
        "vllm": VLLMRunner,
        "llamacpp": LlamaCppRunner,
        "vllm_container": VLLMContainerRunner,
    }

    frameworks_config = load_config('config/frameworks.yaml')
    models_config = load_config('config/benchmark_models.yaml')

    model_config = resolve_model_config(model, models_config)
    if not model_config:
        console.print(f"Model {model} not found in benchmark_models.yaml")
        return

    results = []
    for fw_name in framework:
        fw_config = frameworks_config.get('frameworks', {}).get(fw_name, {})
        runner_cls = runners.get(fw_name)
        if not runner_cls:
            console.print(f"Unknown framework {fw_name}, skipping")
            continue

        runner = runner_cls(fw_config, model_config)
        if not runner.check_available():
            console.print(f"Framework {fw_name} not available, skipping")
            continue

        console.print(f"Running {fw_name} benchmark for {model}")

        result = runner.run_benchmark(
            model_key=model,
            input_length=input_length,
            output_length=output_length,
            num_runs=runs,
            warmup_runs=warmup_runs,
            image_path=image,
        )
        results.append(result)

        os.system('sudo sysctl -w vm.drop_caches=3')

    if results:
        console.print("COMPARISON RESULTS")
        from utility.reporting import display_framework_comparison
        display_framework_comparison(results)

        output_path = Path(output)
        output_path.mkdir(parents=True, exist_ok=True)
        comparison = {
            "model": model,
            "input_length": input_length,
            "output_length": output_length,
            "num_runs": runs,
            "frameworks": [r.to_dict() for r in results],
        }
        json_path = output_path / f"{model.replace('/', '--')}_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(json_path, 'w') as f:
            json.dump(comparison, f, indent=2)
        console.print(f"Comparison saved to {json_path}")
    else:
        console.print("No frameworks completed successfully")


@cli.command()
@click.option('--work-dir', '-w', required=True, help='Directory containing VLMEvalKit prediction files')
@click.option('--model', '-m', multiple=True, help='Model ID(s) — used to label reports')
@click.option('--dataset', '-d', multiple=True, help='Dataset name filter (optional)')
@click.option('--output', '-o', default=None, help='Output directory for extraction JSONs (defaults to work-dir)')
@click.option('--no-embedding', is_flag=True, default=False, help='Disable embedding fallback (Stage 6)')
@click.option('--relaxed-numeric', is_flag=True, default=False, help='Allow 5% tolerance for numeric answers instead of exact match')
@click.option('--circular-eval', is_flag=True, default=None, help='Force circular accuracy evaluation (auto-detected by default)')
@click.option('--verbose', '-v', is_flag=True, help='Verbose extraction output (schema, quirks, per-row stages)')
def extract(work_dir, model, dataset, output, no_embedding, relaxed_numeric, circular_eval, verbose):
    from extraction.pipeline import extract_from_workdir

    output_dir = Path(output) if output else Path(work_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_ids = list(model) if model else ["unknown"]
    datasets = list(dataset) if dataset else None

    for model_id in model_ids:
        console.print(f"Extracting answers for model: {model_id}")
        try:
            reports = extract_from_workdir(
                work_dir=work_dir,
                model_id=model_id,
                datasets=datasets,
                use_embedding_fallback=not no_embedding,
                relaxed_numeric=relaxed_numeric,
                circular_eval=circular_eval,
                verbose=verbose,
            )
            for report in reports:
                report_path = output_dir / f"extraction_{report.dataset_name}_{report.model_id.replace('/', '--')}.json"
                with open(report_path, 'w') as f:
                    json.dump(report.to_dict(), f, indent=2)
                summary = report.summary
                acc_str = f"accuracy={summary.accuracy:.4f}"
                if summary.circular_accuracy is not None:
                    acc_str += f" circular={summary.circular_accuracy:.4f} ({summary.total_groups} groups)"
                console.print(
                    f"  [{report.dataset_name}] {acc_str} "
                    f"precision_est={summary.parser_precision_estimate:.4f} "
                    f"total={summary.total_questions}"
                )
                console.print(f"  Saved to: {report_path}")
        except Exception as e:
            console.print(f"Extraction failed for {model_id}: {e}")


@cli.command()
def list_models():
    models_config = load_config('config/models.yaml')

    table = Table(title="Current Models")
    table.add_column("Name")
    table.add_column("HuggingFace ID")
    table.add_column("Type")

    for name, config in models_config['models'].items():
        table.add_row(
            name,
            config['hf_id'],
            config['type']
        )

    console.print(table)


@cli.command()
def system_check():
    print_sys_info()

    import torch
    if torch.cuda.is_available():
        console.print("CUDA available")
    else:
        console.print("CUDA not available")


def main():
    cli()


if __name__ == '__main__':
    main()
