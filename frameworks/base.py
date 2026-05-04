from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Any, Optional
from datetime import datetime


@dataclass
class FrameworkBenchmarkResult:
    framework: str
    model_key: str
    input_length: int
    output_length: int
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    metrics: Dict[str, Any] = field(default_factory=dict)
    framework_native: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "framework": self.framework,
            "model_key": self.model_key,
            "input_length": self.input_length,
            "output_length": self.output_length,
            "timestamp": self.timestamp,
            "metrics": self.metrics,
            "framework_native": self.framework_native,
            "metadata": self.metadata,
        }


class FrameworkRunner(ABC):

    def __init__(self, name: str, framework_config: dict, model_config: dict):
        self.name = name
        self.framework_config = framework_config
        self.model_config = model_config

    @abstractmethod
    def check_available(self) -> bool:
        pass

    @abstractmethod
    def prepare_model(self, model_key: str) -> Optional[str]:
        pass

    @abstractmethod
    def run_benchmark(
        self,
        model_key: str,
        input_length: int,
        output_length: int,
        num_runs: int,
        warmup_runs: int,
        **kwargs,
    ) -> FrameworkBenchmarkResult:
        pass
