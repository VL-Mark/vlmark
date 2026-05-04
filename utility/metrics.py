import re
import numpy as np
from typing import List, Dict, Optional


def calculate_statistics(values: List[float]) -> Dict[str, float]:
    arr = np.array(values)

    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "p25": float(np.percentile(arr, 25)),
        "p75": float(np.percentile(arr, 75)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
    }


def percentile_from_histogram(buckets: list, p: float) -> Optional[float]:
    finite = [(b[0], b[1]) for b in buckets if b[0] != float('inf')]
    if not finite:
        return None
    total = buckets[-1][1]
    if total == 0:
        return None
    target = p / 100.0 * total
    for i, (ub, cum) in enumerate(finite):
        if cum >= target:
            if i == 0:
                return float(ub)
            prev_ub, prev_cum = finite[i - 1]
            if cum == prev_cum:
                return float(prev_ub)
            frac = (target - prev_cum) / (cum - prev_cum)
            return float(prev_ub + frac * (ub - prev_ub))
    return float(finite[-1][0])


def stats_from_histogram(metric) -> Optional[Dict[str, float]]:
    if not hasattr(metric, 'count') or metric.count == 0:
        return None
    if not hasattr(metric, 'buckets') or not metric.buckets:
        return {"mean": metric.sum / metric.count}
    buckets = metric.buckets
    if isinstance(buckets, dict):
        buckets = [
            (float('inf') if k == '+Inf' else float(k), v)
            for k, v in buckets.items()
        ]
    return {
        "mean": metric.sum / metric.count,
        "p50":  percentile_from_histogram(buckets, 50),
        "p95":  percentile_from_histogram(buckets, 95),
        "p99":  percentile_from_histogram(buckets, 99),
    }


class ParsedHistogram:
    """Duck-type compatible with vllm.v1.metrics.reader histogram objects."""
    def __init__(self, name: str, buckets: list, sum_: float, count: float):
        self.name = name
        self.buckets = buckets  # list of (upper_bound, cumulative_count)
        self.sum = sum_
        self.count = count


def parse_prometheus_histograms(text: str, metric_names: set) -> Dict[str, "ParsedHistogram"]:

    histograms: Dict[str, dict] = {}

    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue

        # Parse: metric_name{labels} value
        m = re.match(r'^([A-Za-z_:][A-Za-z0-9_:]*)\{?([^}]*)\}?\s+([\d.+\-eEinf]+)', line)
        if not m:
            continue

        full_name, labels_str, value_str = m.group(1), m.group(2), m.group(3)
        try:
            value = float(value_str)
        except ValueError:
            continue

        if full_name.endswith("_bucket"):
            base = full_name[: -len("_bucket")]
            if base not in metric_names:
                continue
            le_m = re.search(r'le="([^"]+)"', labels_str)
            if not le_m:
                continue
            le = float("inf") if le_m.group(1) == "+Inf" else float(le_m.group(1))
            histograms.setdefault(base, {"buckets": [], "sum": 0.0, "count": 0.0})
            histograms[base]["buckets"].append((le, value))

        elif full_name.endswith("_sum"):
            base = full_name[: -len("_sum")]
            if base not in metric_names:
                continue
            histograms.setdefault(base, {"buckets": [], "sum": 0.0, "count": 0.0})
            histograms[base]["sum"] = value

        elif full_name.endswith("_count"):
            base = full_name[: -len("_count")]
            if base not in metric_names:
                continue
            histograms.setdefault(base, {"buckets": [], "sum": 0.0, "count": 0.0})
            histograms[base]["count"] = value

    return {
        name: ParsedHistogram(name, sorted(d["buckets"]), d["sum"], d["count"])
        for name, d in histograms.items()
    }


def format_metric(value: float, unit: str = "") -> str:
    if unit == "ms":
        return f"{value:.2f} ms"
    elif unit == "GB":
        return f"{value:.2f} GB"
    elif unit == "%":
        return f"{value:.1f}%"
    else:
        return f"{value:.2f}"