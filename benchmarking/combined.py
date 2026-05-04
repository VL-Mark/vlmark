import os
import time
import yaml
import logging
from typing import Optional
from PIL import Image
import sys, torch
from utility.reporting import display_benchmark_results
from utility.metrics import calculate_statistics, stats_from_histogram

from utility.hardware import TegraPowerMonitor, tegrastats_available, gpu_memory_used_gb


def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def find_protected_spans(token_ids: list[int], special_ids: set[int]) -> list[tuple[int, int]]:
    spans = []
    in_span = False
    start = 0

    for i, tid in enumerate(token_ids):
        if tid in special_ids:
            if not in_span:
                start = i
                in_span = True
        else:
            if in_span:
                spans.append((start, i))
                in_span = False

    if in_span:
        spans.append((start, len(token_ids)))

    return spans

def encode_to_fixed_length(tokenizer, prompt: str, length: int) -> list[int]:
    token_ids = tokenizer.encode(prompt)

    if len(token_ids) > length:
        special_ids = set(tokenizer.all_special_ids)

        if hasattr(tokenizer, "added_tokens_encoder"):
            special_ids.update(tokenizer.added_tokens_encoder.values())

        protected = find_protected_spans(token_ids, special_ids)

        total_protected = sum(e - s for s, e in protected)
        if total_protected >= length:
            raise ValueError(
                f"Protected token spans ({total_protected} tokens) alone "
                f"exceed desired length ({length}). Increase DESIRED_LENGTH."
            )

        token_ids = truncate_around_protected(token_ids, protected, length)

    else:
        pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id
        token_ids = token_ids + [pad_token_id] * (length - len(token_ids))

    return token_ids

def truncate_around_protected(
    token_ids: list[int],
    protected: list[tuple[int, int]],
    length: int,
) -> list[int]:
    if not protected:
        return token_ids[:length]

    segments = []
    cursor = 0
    for start, end in protected:
        if cursor < start:
            segments.append((token_ids[cursor:start], False))
        segments.append((token_ids[start:end], True))
        cursor = end
    if cursor < len(token_ids):
        segments.append((token_ids[cursor:], False))

    protected_total = sum(len(s) for s, p in segments if p)
    free_budget     = length - protected_total
    free_total      = sum(len(s) for s, p in segments if not p)

    result = []
    for tokens, is_protected in segments:
        if is_protected:
            result.extend(tokens)
        else:
            if free_total == 0:
                keep = 0
            else:
                keep = round(len(tokens) / free_total * free_budget)
            result.extend(tokens[-keep:] if keep else [])

    return result

def build_prompt(model_config: dict, tokenizer, image: Image.Image, text: str) -> str:
    prompt_format = model_config.get("prompt_format")
    if prompt_format:
        return prompt_format.format(text=text)
    # Fix for internvl
    image_token = model_config.get("image_token")
    if image_token:
        messages = [[{"role": "user", "content": f"{image_token}\n{text}"}]]
        prompts = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        return prompts[0]

    chat_template_content = model_config.get("chat_template_content")
    if chat_template_content:
        messages = [{"role": "user", "content": chat_template_content.format(text=text)}]
    else:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text",  "text": text},
                ],
            }
        ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )

def serialize_metrics(metrics):
    serialized = []
    for metric in metrics:
        metric_dict = {
            "name": metric.name,
            "labels": metric.labels,
        }
        if hasattr(metric, 'value'):
            metric_dict['value'] = metric.value
        if hasattr(metric, 'buckets'):
            metric_dict['buckets'] = metric.buckets
        if hasattr(metric, 'sum'):
            metric_dict['sum'] = metric.sum
        if hasattr(metric, 'count'):
            metric_dict['count'] = metric.count
        serialized.append(metric_dict)
    return serialized

def run_inference_benchmark(model_key: str, gpu_mem_util: Optional[float], desired_input_length: int, output_len: int, run_amount: int, warmup_run_amount: int, enable_vllm_logging: bool = False, display_results: bool = True, image_path: str = "data/cat.jpg", enable_prefix_caching: bool = False, image_token_buffer: int = 1024, max_model_len: int = None, quantization: str = None, no_image: bool = False):
    logging.getLogger("vllm").setLevel(
        logging.DEBUG if enable_vllm_logging else logging.ERROR
    )

    from vllm import LLM, SamplingParams
    try:
        from vllm.v1.metrics.reader import Counter, Gauge, Histogram, Vector
        HAS_METRICS_READER = True
    except ImportError:
        print("Could not import vllm.v1.metrics.reader. Native metrics dumping might be limited.")
        HAS_METRICS_READER = False

    print(f"Python:  {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__}")

    if not torch.cuda.is_available():
        print("CUDA is not available on this system.")
        return None

    print(f"CUDA Available: True ({torch.cuda.get_device_name(0)})")

    CONFIG_PATH = os.path.join(os.path.dirname(__file__), "../config/benchmark_models.yaml")
    config = load_config(CONFIG_PATH)
    model_map = config.get("models", {})
    model_config = model_map.get(model_key)

    if not model_config:
        best_key, best_config, best_len = None, None, 0
        for key, config in model_map.items():
            if config.get("enabled", False) and "family" in config:
                family = config["family"]
                if model_key.lower().startswith(family.lower()) and len(family) > best_len:
                    best_key, best_config, best_len = key, config, len(family)
        if best_config:
            print(f"Found family match: {best_key} for {model_key}")
            model_config = best_config.copy()
            model_config["model_name"] = model_key

    if not model_config or not model_config.get("enabled", False):
        print(f"Model {model_key} is not enabled or does not exist in the configuration.")
        return

    print(f"Testing model: {model_key}")
    llm = None
    try:
        model_name = model_config["model_name"]
        engine_args = dict(model_config.get("engine_args", {}))

        if gpu_mem_util is not None:
            engine_args["gpu_memory_utilization"] = gpu_mem_util
        elif "gpu_memory_utilization" not in engine_args:
            engine_args["gpu_memory_utilization"] = 0.9
        if "trust_remote_code" not in engine_args:
            engine_args["trust_remote_code"] = True
        if max_model_len is not None:
            engine_args["max_model_len"] = max_model_len
        if enable_prefix_caching:
            engine_args["enable_prefix_caching"] = True
        if quantization is not None:
            engine_args["quantization"] = quantization
            if quantization == "bitsandbytes":
                engine_args["load_format"] = "bitsandbytes"
        # internvl image fix
        if "limit_mm_per_prompt" not in engine_args and model_config.get("image_token"):
            engine_args["limit_mm_per_prompt"] = {"image": 1}

        if "fp8" in model_name.lower():
            raise ValueError(f"Model {model_name} appears to be FP8 quantized. FP8 models are currently not supported due to kernel complications.")

        print(f"Model name: {model_name}")
        llm = LLM(model=model_name, disable_log_stats=False, **engine_args)
        tokenizer = llm.get_tokenizer()

        if no_image:
            prompt = "Your prompt goes here."
            token_ids = encode_to_fixed_length(tokenizer, prompt, desired_input_length)
            assert len(token_ids) == desired_input_length, f"Got {len(token_ids)} tokens"
            inputs = {"prompt_token_ids": token_ids}
        else:
            image = Image.open(image_path)
            prompt = build_prompt(model_config, tokenizer, image, "Your prompt goes here.")
            token_ids = encode_to_fixed_length(tokenizer, prompt, desired_input_length)
            assert len(token_ids) == desired_input_length, f"Got {len(token_ids)} tokens"
            inputs = {
                "prompt_token_ids": token_ids,
                "multi_modal_data": {"image": image},
            }
        # Resolve stop token IDs from model config (e.g. InternVL3 needs explicit stop tokens)
        stop_token_ids = None
        if model_config.get("stop_tokens"):
            stop_token_ids = [
                tokenizer.convert_tokens_to_ids(t)
                for t in model_config["stop_tokens"]
            ]
            stop_token_ids = [tid for tid in stop_token_ids if tid is not None]

        sampling_params = SamplingParams(
            max_tokens=output_len,
            ignore_eos=True,
            temperature=0.0,
            **({"stop_token_ids": stop_token_ids} if stop_token_ids else {}),
        )

        print("Warming up")
        for _ in range(warmup_run_amount):
            llm.generate(inputs, sampling_params=sampling_params)

        print(f"Running benchmark ({run_amount} runs)")

        baseline_mem_gb = gpu_memory_used_gb()
        power_tracker = TegraPowerMonitor() if tegrastats_available() else None
        if power_tracker:
            power_tracker.start()

        manual_latencies = []
        manual_tokens = []

        for i in range(run_amount):
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            start_wall = time.perf_counter()
            outputs = llm.generate(inputs, sampling_params=sampling_params)

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            end_wall = time.perf_counter()

            latency = end_wall - start_wall
            output = outputs[0]
            num_tokens = len(output.outputs[0].token_ids)

            manual_latencies.append(latency)
            manual_tokens.append(num_tokens)

            print(f"Run {i + 1}: {latency:.4f}s | {num_tokens} tokens | {num_tokens / latency:.2f} tok/s")

        if power_tracker:
            power_tracker.stop()

        print(outputs[0].outputs[0].text)

        timing_metrics = {
            "vllm:time_to_first_token_seconds":  "ttft",
            "vllm:request_prefill_time_seconds": "prefill",
            "vllm:request_decode_time_seconds":  "decode",
            "vllm:request_queue_time_seconds":   "queue",
            "vllm:inter_token_latency_seconds":  "inter_token_latency",
            "vllm:e2e_request_latency_seconds":  "e2e_vllm",
        }
        metrics_data = []
        vllm_timing = {}
        if HAS_METRICS_READER:
            try:
                metrics_data = llm.get_metrics()
                if not metrics_data:
                    print("No metrics returned from llm.get_metrics()")
                for metric in metrics_data:
                    key = timing_metrics.get(metric.name)
                    if key:
                        stats = stats_from_histogram(metric)
                        if stats:
                            vllm_timing[key] = stats
            except Exception as e:
                print(f"Error reading/processing metrics: {e}")
        else:
            print("Native metrics reader not available.")

        latency_stats = calculate_statistics(manual_latencies)
        per_run_tps = [t / l for t, l in zip(manual_tokens, manual_latencies)]
        tps_stats = calculate_statistics(per_run_tps)

        memory_stats = power_tracker.memory_stats(baseline_mem_gb) if power_tracker else {}
        power_stats = power_tracker.power_stats() if power_tracker else {}
        per_run_data = [
            {
                "run": i + 1,
                "e2e_latency_s": manual_latencies[i],
                "tokens": manual_tokens[i],
                "tps": per_run_tps[i],
            }
            for i in range(len(manual_latencies))
        ]

        manual_stats = {
            "e2e_manual": {
                "mean": latency_stats["mean"],
                "std":  latency_stats["std"],
                "p95":  latency_stats["p95"],
                "p99":  latency_stats["p99"],
            },
            "tps": {
                "mean": tps_stats["mean"],
                "std":  tps_stats["std"],
                "p95":  tps_stats["p95"],
                "p99":  tps_stats["p99"],
            },
            **vllm_timing,
            "memory": memory_stats,
            "power": power_stats,
        }
        
        if display_results:
            display_benchmark_results(metrics_data, manual_stats)
        
        try:
            vllm_metrics = serialize_metrics(metrics_data)
        except Exception as e:
            print(f"Error serializing metrics: {e}")
            vllm_metrics = []

        return {
            "vllm_metrics": vllm_metrics,
            "manual_stats": manual_stats,
            "memory_stats": memory_stats,
            "power_stats": power_stats,
            "per_run": per_run_data,
        }

    except Exception as e:
        print(f"Error with model {model_key}: {e}")
        return None
    finally:
        if llm is not None:
            try:
                del llm
            except Exception as e:
                print(f"Note: LLM cleanup raised: {e} (expected during worker shutdown)")
        torch.cuda.empty_cache()
        os.system('sudo sysctl -w vm.drop_caches=3')