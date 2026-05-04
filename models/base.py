from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
from PIL import Image
import torch


class BaseVLM(ABC):

    def __init__(self, model_id: str, implementation_type: str = "transformers", device: str = "cuda", dtype: str = "float16", quantization: Optional[str] = None):
        self.model_id = model_id
        self.implementation_type = implementation_type
        self.device = device
        self.dtype = self._parse_dtype(dtype)
        self.quantization = quantization
        self.model = None
        self.processor = None

    @abstractmethod
    def load(self) -> None:
        pass

    @abstractmethod
    def inference(
            self,
            image: Image.Image,
            prompt: str,
            **kwargs
    ) -> str:
        pass

    @abstractmethod
    def batch_inference(
            self,
            images: List[Image.Image],
            prompts: List[str],
            **kwargs
    ) -> List[str]:
        pass

    def get_memory_usage(self) -> Dict[str, float]:
        if not torch.cuda.is_available():
            return {}

        return {
            "allocated_gb": torch.cuda.memory_allocated(self.device) / 1e9,
            "reserved_gb": torch.cuda.memory_reserved(self.device) / 1e9,
            "max_allocated_gb": torch.cuda.max_memory_allocated(self.device) / 1e9,
        }

    def reset_memory_stats(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)

    def clear_cache(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def _parse_dtype(dtype: str) -> torch.dtype:
        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        return dtype_map.get(dtype, torch.float16)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(model_id='{self.model_id}')"
