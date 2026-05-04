import re
import shutil
import subprocess
import threading

power_re = re.compile(r'(\w+)\s+(\d+)mW/\d+mW')
ram_re = re.compile(r'RAM (\d+)/\d+MB')

#GPU only
gpu_rails = {"VDD_GPU", "VDD_CPU_GPU_CV", "VDD_CPU_GPU_CVA", "GPU"}
#CPU + SOC + memory subsystem combined
cpu_soc_rails = {"VDD_CPU_SOC_MSS", "VDD_CPU_SOC", "VDD_SOC"}

total_rails = {"VIN", "VDD_IN", "VDD_SYS", "VDD_TOTAL", "VDD_SYS5V", "SYS5V"}


def tegrastats_available() -> bool:
    return shutil.which("tegrastats") is not None


def parse_line(line: str) -> dict:
    result = {}
    m = ram_re.search(line)
    if m:
        result["ram_used_gb"] = int(m.group(1)) / 1024
    power = {}
    for m in power_re.finditer(line):
        power[m.group(1)] = int(m.group(2))
    if power:
        result["power_mw"] = power
    return result


def gpu_memory_used_gb() -> float:
    if not tegrastats_available():
        return 0.0
    proc = subprocess.Popen(
        ["tegrastats"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
    )
    try:
        line = proc.stdout.readline()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    return parse_line(line).get("ram_used_gb", 0.0)


class TegraPowerMonitor:
    def __init__(self, interval_ms: int = 100):
        self.interval_ms = interval_ms
        self.power_samples: dict[str, list[float]] = {}
        self.ram_samples: list[float] = []
        self._stop = threading.Event()
        self._proc = None
        self._thread = None

    def available(self) -> bool:
        return tegrastats_available()

    def start(self):
        self._proc = subprocess.Popen(
            ["tegrastats", "--interval", str(self.interval_ms)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self._thread = threading.Thread(target=self.parse, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if self._thread:
            self._thread.join(timeout=5)

    def parse(self):
        for line in self._proc.stdout:
            if self._stop.is_set():
                break
            parsed = parse_line(line)
            if "ram_used_gb" in parsed:
                self.ram_samples.append(parsed["ram_used_gb"])
            for rail, mw in parsed.get("power_mw", {}).items():
                self.power_samples.setdefault(rail, []).append(mw / 1000.0)

    def power_stats(self) -> dict:
        if not self.power_samples:
            return {}
        gpu_rail     = next((r for r in ["VDD_GPU", "VDD_CPU_GPU_CV", "VDD_CPU_GPU_CVA", "GPU"] if r in self.power_samples), None)
        cpu_soc_rail = next((r for r in ["VDD_CPU_SOC_MSS", "VDD_CPU_SOC", "VDD_SOC"] if r in self.power_samples), None)
        total_rail   = next((r for r in ["VIN", "VDD_IN", "VDD_SYS", "VDD_TOTAL", "VDD_SYS5V", "SYS5V"] if r in self.power_samples), None)

        result = {}
        if gpu_rail:
            s = self.power_samples[gpu_rail]
            result["gpu_rail"]   = gpu_rail
            result["gpu_mean_w"] = sum(s) / len(s)
            result["gpu_peak_w"] = max(s)
        if cpu_soc_rail:
            s = self.power_samples[cpu_soc_rail]
            result["cpu_soc_rail"]   = cpu_soc_rail
            result["cpu_soc_mean_w"] = sum(s) / len(s)
            result["cpu_soc_peak_w"] = max(s)
        if total_rail:
            s = self.power_samples[total_rail]
            result["total_rail"]   = total_rail
            result["total_mean_w"] = sum(s) / len(s)
            result["total_peak_w"] = max(s)
        # VIN_SYS_5V0 is 5V I/O peripherals only
        if "VIN_SYS_5V0" in self.power_samples:
            s = self.power_samples["VIN_SYS_5V0"]
            result["io_5v_mean_w"] = sum(s) / len(s)
            result["io_5v_peak_w"] = max(s)
        primary = total_rail or gpu_rail
        if primary:
            s = self.power_samples[primary]
            result["mean_w"] = sum(s) / len(s)
            result["peak_w"] = max(s)
            result["rail"]   = primary
        return result

    def memory_stats(self, baseline_gb: float = 0.0) -> dict:
        if not self.ram_samples:
            return {}
        peak_gb = max(self.ram_samples)
        return {
            "baseline_gb": baseline_gb,
            "peak_gb":     peak_gb,
            "overhead_gb": peak_gb - baseline_gb,
        }

    def all_rails(self) -> dict:
        return {
            rail: {"mean_w": sum(s) / len(s), "peak_w": max(s)}
            for rail, s in self.power_samples.items()
        }
