import platform
import psutil
import torch
from typing import Dict, Any


def get_sys_info() -> Dict[str, Any]:
    info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "cpu_count": psutil.cpu_count(),
        "memory_gb": psutil.virtual_memory().total / 1e9,
    }

    info["pytorch_version"] = torch.__version__
    info["cuda_available"] = torch.cuda.is_available()

    if torch.cuda.is_available():
        info["cuda_version"] = torch.version.cuda
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_memory_gb"] = torch.cuda.get_device_properties(0).total_memory / 1e9

    return info


def print_sys_info() -> None:
    info = get_sys_info()

    print("\n" + "=" * 60)
    print("SysInfo")
    print("=" * 60)

    for key, value in info.items():
        formatted_key = key.replace("_", " ").title()
        print(f"{formatted_key:20s}: {value}")

    print("=" * 60 + "\n")
