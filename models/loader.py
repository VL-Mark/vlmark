from typing import Dict, Any, Optional
from models.base import BaseVLM
from models.qwen import Qwen3VL2BThinkingTransformers, Qwen3VL2BThinkingvLLm
from models.paligemma import Paligemma2PT3BTransformers, Paligemma2PT3BvLLM
from models.ministral import Ministral3Reasoning14BTransformers, Ministral3Reasoning14BvLLM
from models.gemma import Gemma34BItTransformers, Gemma34BItvLLM


def create_model(model_name: str, config: Dict[str, Any], inference_implementation: str = 'transformers', quantization: Optional[str] = None) -> BaseVLM:
    model_map = {
        "qwen3vl": {
            "transformers": Qwen3VL2BThinkingTransformers,
            "vllm": Qwen3VL2BThinkingvLLm,
        },
        "paligemma2_3b": {
            "transformers": Paligemma2PT3BTransformers,
            "vllm": Paligemma2PT3BvLLM,
        },
        "ministral3": {
            "transformers": Ministral3Reasoning14BTransformers,
            "vllm": Ministral3Reasoning14BvLLM,
        },
        "gemma3": {
            "transformers": Gemma34BItTransformers,
            "vllm": Gemma34BItvLLM,
        }
    }

    model_type = config.get("type", "qwen3vl")
    implementation_map = model_map.get(model_type, {})
    model_class = implementation_map.get(inference_implementation)

    if model_class is None:
        raise ValueError(f"Unknown model: {model_type} or implementation type {inference_implementation}")

    return model_class(
        model_id=config["hf_id"],
        device=config.get("device", "cuda"),
        dtype=config.get("default_dtype", "float16"),
        quantization=quantization
    )
