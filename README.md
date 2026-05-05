# Edge Performance of Vision-Language Models on the NVIDIA Jetson Thor
This repository is the official implementation of Edge Performance of the paper Vision-Language Models on the NVIDIA Jetson Thor.

## Requirements

Tested on Jetson Thor (Blackwell, SM 110) with CUDA 13.0 at `/usr/local/cuda-13.0`, aarch64, FFmpeg 6.0+.

### 1. Python packages

```bash
pip install torch torchvision
pip install uv
uv pip install vllm --torch-backend=auto  # see https://docs.vllm.ai/
pip install click==8.3.1 pyyaml==6.0.3 rich==14.3.3 \
            requests==2.32.5 num2words==0.5.14
pip install ninja triton qwen-vl-utils==0.0.14
pip install flash-attn --extra-index-url \
    https://pypi.jetson-ai-lab.io/sbsa/cu130
pip install -v --no-build-isolation -U \
    git+https://github.com/facebookresearch/xformers.git@main#egg=xformers
```

### 2. decord (build from source)

No prebuilt wheel targets SM 110 + CUDA 13 + FFmpeg 6, so decord is built locally.

```bash
git clone --recursive https://github.com/dmlc/decord
cd decord

export CUDA_PATH=/usr/local/cuda-13.0
export PATH=$CUDA_PATH/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_PATH/lib64:$LD_LIBRARY_PATH

TEGRA_LIB=$(find /usr/lib/aarch64-linux-gnu -name "libnvcuvid.so.1" \
            -print -quit | xargs dirname)
sudo ln -sf $TEGRA_LIB/libnvcuvid.so.1 $CUDA_PATH/lib64/libnvcuvid.so

# FFmpeg 6.0+ source patches
sed -i '24i #include <libavcodec/bsf.h>' src/video/ffmpeg/ffmpeg_common.h
sed -i 's/AVCodec \*dec = NULL/const AVCodec \*dec = NULL/g' src/video/video_reader.cc
sed -i 's/\bAVCodec \*dec\b/const AVCodec \*dec/g' src/video/video_reader.cc
sed -i 's/AVInputFormat \*iformat/const AVInputFormat \*iformat/g' src/video/nvcodec/cuda_threaded_decoder.h
sed -i 's/AVInputFormat \*iformat/const AVInputFormat \*iformat/g' src/video/nvcodec/cuda_threaded_decoder.cc
sed -i 's/fmt_ctx_->iformat/(AVInputFormat \*)fmt_ctx_->iformat/g' src/video/video_reader.cc
sed -i 's/const const/const/g' src/video/nvcodec/cuda_threaded_decoder.h
sed -i 's/const const/const/g' src/video/nvcodec/cuda_threaded_decoder.cc

mkdir -p build && cd build
cmake .. \
    -DUSE_CUDA=ON \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=110 \
    -DCUDA_TOOLKIT_ROOT_DIR=$CUDA_PATH
make -j$(nproc)

# Python bindings
cd ../python && pip install .
```

### 3. VLMEvalKit (forked)

```bash
git clone https://github.com/VL-Mark/VLMEvalKit.git
cd VLMEvalKit && pip install -e .
```

Specify its location via `paths.vlmevalkit` in `config/default.yaml`. The `VLMEVALKIT_DIR` environment variable, if set, overrides the config value.

### 4. Backend runtimes

**llama.cpp** — build with CUDA per the [upstream guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md#cuda) and set the binary path in the project config.

**vLLM (Docker)**:
```bash
docker pull nvcr.io/nvidia/vllm:26.02-py3
```
Set the image tag in the project config.

## Evaluation

To evaluate models using the framework provided in this repository, the following commands are available:


### `run` - unified benchmark runner

Runs vLLM performance benchmarks and/or VLMEvalKit qualitative evaluation for one or more models.

```
python cli.py run -m MODEL [OPTIONS]
```

**Performance benchmark:**
```
python cli.py run -m "Qwen/Qwen3-VL-4B-Instruct" --run-vllm-bench \
  --vllm-runs 20 --vllm-warmup-runs 3 --vllm-input-length 512 --vllm-output-length 128
```

**Qualitative evaluation:**
```
python cli.py run -m "Qwen/Qwen3-VL-4B-Instruct" -d MMBench_DEV_EN --vlmeval-exec-mode API
```

**Both at once, multiple models:**
```
python cli.py run -m "Qwen/Qwen3.5-2B" -m "Qwen/Qwen3.5-4B" \
  --run-vllm-bench -d MMBench_DEV_EN -o ./results
```

Key options:

| Flag | Default | Description                                                       |
|---|---|-------------------------------------------------------------------|
| `--run-vllm-bench` | off | Run vLLM latency/throughput benchmark                             |
| `-d`, `--vlmeval-data` | none | VLMEvalKit dataset(s) (e.g. MMBench_DEV_EN, ChartQA, DocVQA, etc) |
| `--vllm-gpu-mem-util` | from config (else 0.9) | Max. fraction of GPU memory for vLLM                              |
| `--vllm-input-length` | 512 | Input token count                                                 |
| `--vllm-output-length` | 128 | Output token count                                                |
| `--vllm-runs` | 10 | Number of timed runs                                              |
| `--vllm-warmup-runs` | 2 | Warmup runs (not timed)                                           |
| `--vllm-no-image` | off | Text-only mode, no image input                                    |
| `--vllm-enable-prefix-caching` | off | Reuse KV cache for identical prefixes                             |
| `--vllm-max-model-len` | from config | Override max context length                                       |
| `--vlmeval-exec-mode` | Subprocess | `Subprocess` or `API` (via vLLM server)                           |
| `--vlmeval-limit` | all | Limit number of eval samples                                      |
| `--vlmeval-reuse` | off | Reuse prediction files from previous runs                         |
| `-q`, `--quantization` | none | Quantization method (awq, gptq, bitsandbytes)                     |
| `-o`, `--output` | ./results | Output directory                                                  |
| `-v`, `--verbose` | off | Enable vLLM logging                                               |

Outputs to `./results/<model>/` with separate directories for `vllm_performance/` and `vlmeval/`, plus a `summary_*.json` per model and a `run_comparison_*.json` across all models.

### `vllm-benchmark` - standalone vLLM profiling

Runs the vLLM performance benchmark for a single model without VLMEvalKit.

```
python cli.py vllm-benchmark -m "Qwen/Qwen3-VL-4B-Instruct" \
  --input-length 2048 --output-length 512 --runs 20 -o ./results
```

Collects: end-to-end latency (mean, std, p95, p99), throughput (tokens/sec), time-to-first-token, prefill time, decode time, GPU memory (baseline, peak, overhead), power consumption per rail.

| Flag | Default | Description |
|---|---|---|
| `-m`, `--model` | required | Model to benchmark (key or HuggingFace ID) |
| `--gpu-mem-util` | from config (else 0.9) | Fraction of GPU memory for vLLM |
| `--input-length` | 512 | Input token count |
| `--output-length` | 128 | Output token count |
| `--runs` | 10 | Number of timed runs |
| `--warmup-runs` | 2 | Warmup runs (not timed) |
| `--image` | cat.jpg | Path to input image |
| `--no-image` | off | Text-only benchmark, no image input |
| `--enable-prefix-caching` | off | Reuse KV cache for identical prefixes |
| `--image-token-buffer` | 1024 | Extra token budget reserved for image tokens |
| `-q`, `--quantization` | none | Quantization method (awq, gptq, bitsandbytes) |
| `-o`, `--output` | none | Output directory (omit to skip saving) |
| `-v`, `--verbose` | off | Enable vLLM logging |

### `vlmeval` - VLMEvalKit wrapper

Runs qualitative evaluation directly through VLMEvalKit.

```
python cli.py vlmeval -d MMBench_DEV_EN -m "Qwen/Qwen3-VL-4B-Instruct" --mode all
```

| Flag | Default | Description |
|---|---|---|
| `-d`, `--data` | required | Dataset(s) to evaluate (e.g. MMBench_DEV_EN, ChartQA, DocVQA) |
| `-m`, `--model` | required | Model(s) to evaluate |
| `-c`, `--config` | none | YAML config file (can supply data and model lists) |
| `--mode` | all | `all` (infer + eval) or `infer` (inference only) |
| `-e`, `--exec_mode` | Subprocess | `Subprocess` (direct execution) or `API` (via vLLM server) |
| `--nproc` | 4 | Number of threads for API calling |
| `--limit` | all | Limit number of eval samples |
| `--reuse` | off | Reuse prediction files from previous runs |
| `-s`, `--system-prompt` | none | System prompt for API mode |
| `--port` | 8000 | Port for vLLM server in API mode |
| `--retry` | none | Number of retries for failed API requests |
| `--timeout` | none | Timeout in seconds per API request |
| `--max-tokens` | none | Max tokens for model generation |
| `-q`, `--quantization` | none | Quantization method |
| `--work-dir` | results | Output directory |
| `-v`, `--verbose` | off | Verbose output |

### `framework-benchmark` - single framework test

Benchmark a model on a specific framework.

```
python cli.py framework-benchmark -m qwen2_5_vl -f vllm
python cli.py framework-benchmark -m qwen2_5_vl -f llamacpp
```

| Flag | Default | Description |
|---|---|---|
| `-m`, `--model` | required | Model key from benchmark_models.yaml |
| `-f`, `--framework` | required | Framework: `vllm`, `llamacpp`, or `vllm_container` |
| `--input-length` | 512 | Input token count |
| `--output-length` | 128 | Output token count |
| `--runs` | 10 | Number of timed runs |
| `--warmup-runs` | 2 | Warmup runs (not timed) |
| `--image` | cat.jpg | Path to input image |
| `-o`, `--output` | ./results | Output directory |
| `-v`, `--verbose` | off | Verbose output |

### `compare` - cross-framework comparison

Benchmark the same model across multiple frameworks and produce a comparison table.

```
python cli.py compare -m qwen2_5_vl -f vllm -f llamacpp -f vllm_container
```

| Flag | Default | Description |
|---|---|---|
| `-m`, `--model` | required | Model key from benchmark_models.yaml |
| `-f`, `--framework` | required | Frameworks to compare (specify multiple with repeated `-f`) |
| `--input-length` | 512 | Input token count |
| `--output-length` | 128 | Output token count |
| `--runs` | 10 | Number of timed runs |
| `--warmup-runs` | 2 | Warmup runs (not timed) |
| `--image` | cat.jpg | Path to input image |
| `-o`, `--output` | ./results | Output directory |
| `-v`, `--verbose` | off | Verbose output |

### `benchmark` - legacy benchmarking

Older command using the transformers or vLLM backend directly. Supports latency, throughput, memory, and mmbench benchmarks. Models must be defined in `config/models.yaml`.

```
python cli.py benchmark -m Qwen3-VL-2B-Thinking -b latency -i vllm -n 50
```

### `list_models` / `system_check`

```
python cli.py list_models      # show configured models from config/models.yaml
python cli.py system_check     # print system info and CUDA status
```

## Results

We observe the following results for model performance on the NVIDIA Jetson Thor:

### Inference metrics using vLLM as a backend

All measurements: 512 input tokens, 128 output tokens, 100 runs + 10 warmup, temperature 0, vLLM native, MaxN power mode.

| Model name        | Tokens/s | TTFT (ms) | Avg Power (W) | Energy/req (J) |
|-------------------|----------|-----------|---------------|----------------|
| Deepseek-VL2-Tiny | 164      | 47        | 73.7          | 58             |
| InternVL3-2B      | 74.7     | 26        | 72.2          | 124            |
| Ovis2.5-2B        | 66.2     | 465       | 71.4          | 138            |
| SmolVLM2-2.2B     | 61.0     | 587       | 72.4          | 152            |
| PaliGemma2-3B     | 44.4     | 171       | 72.9          | 210            |
| Qwen2.5-VL-3B     | 38.6     | 78        | 73.1          | 242            |
| BLIP-2-2.7B       | 37.9     | 329       | 68.0          | 241            |
| Qwen3-VL-30B-A3B  | 33.9     | 127       | 80.0          | 303            |
| Phi-4-MM          | 29.8     | 124       | 73.7          | 316            |
| Gemma-3-4B        | 29.1     | 187       | 71.7          | 315            |
| Qwen3-VL-4B       | 29.0     | 88        | 73.5          | 324            |
| LLaVA-OV-7B       | 16.6     | 119       | 73.9          | 568            |
| LLaVA-1.6-7B      | 16.5     | 504       | 72.1          | 560            |
| Molmo2-8B         | 15.7     | 184       | 73.1          | 597            |
| IDEFICS3-8B       | 15.3     | 182       | 73.3          | 613            |
| Pixtral-12B       | 10.3     | 170       | 74.3          | 921            |

While idling, the system draws ~25 W, whereas inference adds 43–55 W, for a total board power of 68–80 W depending on model. Of that, the GPU rail draws only 19–30 W (27–37% of total), the SoC rail 19–21 W, with the remaining 30–33 W going to the memory subsystem and board-level I/O.

VLM inference on the Thor is memory-bandwidth-bound, not compute-bound. At 273 GB/s LPDDR5X bandwidth and ~500 TFLOPS FP16 compute, the operational intensity of matrix-vector products is ~1 FLOP/byte against a hardware ceiling of ~1832 FLOP/byte (500 TFLOPS / 273 GB/s). The low GPU power share reflects this: compute headroom is never the constraint. MoE models (Qwen3-VL-30B-A3B, DeepSeek-VL2-Tiny) benefit especially from the unified memory architecture, as activated parameters are far fewer than total parameters and no expert-swapping penalty applies.

### Quantisation impact (Qwen3.5, vLLM)

4-bit quantisation substantially improves throughput for dense models with negligible accuracy loss (≤1.2 pp on MMBench). MoE power draw seems largely unaffected by quantisation, with dense models drawing up to ~17% more power.

| Model              | Precision  | Tokens/s | Avg Power (W) | Energy/req (J) | MMBench | ChartQA |
|--------------------|------------|----------|---------------|----------------|---------|---------|
| Qwen3.5-27B        | BF16       | 4.6      | 74.8          | 2096           | 93.7    | 88.2    |
| Qwen3.5-27B        | GPTQ-Int4  | 8.8      | 81.5          | 1181           | 93.3    | 88.9    |
| Qwen3.5-27B        | AWQ-4bit   | 13.4     | 87.9          | 839            | 93.8    | 88.4    |
| Qwen3.5-35B-A3B    | BF16       | 36.2     | 74.0          | 262            | 93.7    | 87.7    |
| Qwen3.5-35B-A3B    | GPTQ-Int4  | 46.3     | 73.2          | 202            | 92.5    | 87.6    |
| Qwen3.5-35B-A3B    | AWQ-4bit   | 48.9     | 73.9          | 194            | 93.0    | 87.0    |
| Qwen3.5-122B-A10B  | GPTQ-Int4  | 17.5     | 77.5          | 568            | 92.9    | 87.7    |
| Qwen3.5-122B-A10B  | AWQ-4bit   | 17.0     | 75.7          | 570            | 93.0    | 87.1    |

### Accuracy on select VLMEvalKit benchmarks after answer re-extraction ([MMBench](https://arxiv.org/abs/2307.06281), [ChartQA](https://arxiv.org/abs/2203.10244))

| Model name        | MMBench_DEV_EN | ChartQA |
|-------------------|----------------|---------|
| Deepseek-VL2-Tiny | 74.1           | 69.1    |
| InternVL3-2B      | 86.1           | 78.2    |
| Ovis2.5-2B        | 88.3           | 85.7    |
| SmolVLM2-2.2B     | 76.6           | 73.4    |
| PaliGemma2-3B     | 78.7           | 12.3    |
| Qwen2.5-VL-3B     | 83.4           | 82.9    |
| BLIP-2-2.7B       | 31.4           | 4.3     |
| Qwen3-VL-30B-A3B  | 89.5           | 85.4    |
| Phi-4-MM          | 78.9           | 35.9    |
| Gemma-3-4B        | 79.8           | 52.5    |
| Qwen3-VL-4B       | 89.3           | 83.4    |
| LLaVA-OV-7B       | 86.2           | 80.6    |
| LLaVA-1.6-7B      | 76.6           | 51.6    |
| Molmo2-8B         | 88.1           | 75.5    |
| IDEFICS3-8B       | 82.6           | 79.5    |
| Pixtral-12B       | 81.8           | 84.1    |
