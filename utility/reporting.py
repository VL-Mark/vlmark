import pandas as pd
from rich.console import Console
from rich.table import Table

try:
    from vllm.v1.metrics.reader import Counter, Gauge, Histogram, Vector
except ImportError:
    class Counter: pass
    class Gauge: pass
    class Histogram: pass
    class Vector: pass

console = Console()

def display_benchmark_results(metrics, manual_stats):
    table = Table(title="VLLM Benchmark Results")
    table.add_column("Metric", style="cyan")
    table.add_column("Mean", style="magenta")
    table.add_column("Std", style="magenta")
    table.add_column("P95", style="magenta")
    table.add_column("P99", style="magenta")

    def fmt(v):
        return f"{v:.4f} s" if v is not None else "-"

    timing_labels = {
        "ttft":               "TTFT",
        "prefill":            "Prefill (incl. image enc.)",
        "decode":             "Decode",
        "queue":              "Queue",
        "inter_token_latency":"Inter-token latency",
        "e2e_vllm":           "E2E (vLLM)",
        "e2e_manual":         "E2E (manual wall-clock)",
    }

    def fmt_tps(v):
        return f"{v:.2f} tok/s" if v is not None else "-"

    for key, label in timing_labels.items():
        s = manual_stats.get(key)
        if s:
            table.add_row(label, fmt(s.get("mean")), fmt(s.get("std")), fmt(s.get("p95")), fmt(s.get("p99")))

    tps = manual_stats.get("tps", {})
    table.add_row("Throughput", fmt_tps(tps.get("mean")), fmt_tps(tps.get("std")), fmt_tps(tps.get("p95")), fmt_tps(tps.get("p99")))

    mem = manual_stats.get("memory", {})
    if mem:
        def fmt_gb(v):
            return f"{v:.3f} GB" if v is not None else "-"
        table.add_row("GPU Mem (baseline)", fmt_gb(mem.get("baseline_gb")), "-", "-", "-")
        table.add_row("GPU Mem (peak alloc)", fmt_gb(mem.get("peak_gb")), "-", "-", "-")
        table.add_row("GPU Mem (inference overhead)", fmt_gb(mem.get("overhead_gb")), "-", "-", "-")

    pwr = manual_stats.get("power", {})
    if pwr:
        def fmt_w(v):
            return f"{v:.1f} W" if v is not None else "-"
        rail_label = f" [{pwr['rail']}]" if "rail" in pwr else ""
        table.add_row(f"Power mean{rail_label}", fmt_w(pwr.get("mean_w")), "-", "-", "-")
        table.add_row(f"Power peak{rail_label}", fmt_w(pwr.get("peak_w")), "-", "-", "-")
        if "gpu_mean_w" in pwr and "gpu_rail" in pwr:
            table.add_row(f"Power GPU [{pwr['gpu_rail']}] mean", fmt_w(pwr.get("gpu_mean_w")), "-", "-", "-")
        if "total_mean_w" in pwr and "total_rail" in pwr:
            table.add_row(f"Power total [{pwr['total_rail']}] mean", fmt_w(pwr.get("total_mean_w")), "-", "-", "-")

    console.print(table)

def display_vlmeval_results(report):
    for item in report:
        for model_result, results in item.items():
            table = Table(title=f"VLMEval Results for {model_result}")
            table.add_column("Metric", style="cyan")
            table.add_column("Value", style="magenta")
            for metric, value in results.items():
                table.add_row(metric, str(value))
            console.print(table)

def display_framework_comparison(results):
    table = Table(title="Cross-Framework Comparison")
    table.add_column("Framework", style="cyan")
    table.add_column("E2E (mean)", style="magenta")
    table.add_column("E2E (p95)", style="magenta")
    table.add_column("Throughput (tok/s mean)", style="green")
    table.add_column("Throughput (tok/s p95)", style="green")
    table.add_column("Prefill (tok/s)", style="yellow")
    table.add_column("Peak Mem (GB)", style="blue")
    table.add_column("Power mean (W)", style="red")

    def fmt_s(v):
        return f"{v:.4f}s" if v is not None else "-"

    def fmt_tps(v):
        return f"{v:.2f}" if v is not None else "-"

    def fmt_gb(v):
        return f"{v:.2f}" if v is not None else "-"

    def fmt_w(v):
        return f"{v:.1f}" if v is not None else "-"

    for r in results:
        m = r.metrics
        e2e = m.get("e2e_latency", {})
        tps = m.get("throughput_tps", {})
        prefill = m.get("prefill_tps", {})
        mem = m.get("memory", {})
        pwr = m.get("power", {})

        table.add_row(
            r.framework,
            fmt_s(e2e.get("mean")),
            fmt_s(e2e.get("p95")),
            fmt_tps(tps.get("mean")),
            fmt_tps(tps.get("p95")),
            fmt_tps(prefill.get("mean")) if isinstance(prefill, dict) else "-",
            fmt_gb(mem.get("peak_gb")),
            fmt_w(pwr.get("mean_w")),
        )

    console.print(table)


def to_latex(df, file_path):
    with open(file_path, 'w') as f:
        f.write(df.to_latex())
