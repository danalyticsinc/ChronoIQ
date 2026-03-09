"""
ChronoIQ — Anomaly Detector
Statistical anomaly detection on time series using Z-score and IQR methods.
No heavy ML dependencies — pure Python + math.
"""
import math
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Anomaly:
    index: int
    timestamp: Optional[str]
    value: float
    expected_range: tuple[float, float]
    deviation_score: float
    severity: str   # LOW | MEDIUM | HIGH | CRITICAL


@dataclass
class AnomalyReport:
    series_length: int
    anomalies: list[Anomaly]
    mean: float
    std_dev: float
    min_val: float
    max_val: float
    anomaly_rate: float


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _std(values: list[float], mean: float) -> float:
    if len(values) < 2:
        return 0.0
    variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return math.sqrt(variance)


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * pct / 100
    lo, hi = int(idx), min(int(idx) + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


class AnomalyDetector:
    """Detects anomalies using Z-score and IQR methods."""

    def __init__(self, z_threshold: float = 2.5, iqr_multiplier: float = 1.5):
        self.z_threshold = z_threshold
        self.iqr_multiplier = iqr_multiplier

    def detect(self, values: list[float], timestamps: Optional[list[str]] = None) -> AnomalyReport:
        if len(values) < 4:
            return AnomalyReport(len(values), [], 0, 0, 0, 0, 0)

        mu = _mean(values)
        sigma = _std(values, mu)
        sorted_vals = sorted(values)
        q1 = _percentile(sorted_vals, 25)
        q3 = _percentile(sorted_vals, 75)
        iqr = q3 - q1
        lower = q1 - self.iqr_multiplier * iqr
        upper = q3 + self.iqr_multiplier * iqr

        anomalies = []
        for i, v in enumerate(values):
            z = abs(v - mu) / sigma if sigma > 0 else 0
            iqr_outlier = v < lower or v > upper

            if z > self.z_threshold or iqr_outlier:
                if z > 4.0:
                    severity = "CRITICAL"
                elif z > 3.0:
                    severity = "HIGH"
                elif z > self.z_threshold:
                    severity = "MEDIUM"
                else:
                    severity = "LOW"

                anomalies.append(Anomaly(
                    index=i,
                    timestamp=timestamps[i] if timestamps and i < len(timestamps) else None,
                    value=round(v, 4),
                    expected_range=(round(lower, 4), round(upper, 4)),
                    deviation_score=round(z, 3),
                    severity=severity,
                ))

        return AnomalyReport(
            series_length=len(values),
            anomalies=anomalies,
            mean=round(mu, 4),
            std_dev=round(sigma, 4),
            min_val=round(min(values), 4),
            max_val=round(max(values), 4),
            anomaly_rate=round(len(anomalies) / len(values) * 100, 2),
        )
