"""
ChronoIQ — Trend Forecaster
Simple but effective forecasting using linear regression + moving averages.
No pandas/prophet dependency — pure Python math.
"""
import math
from dataclasses import dataclass
from typing import Optional


@dataclass
class ForecastPoint:
    step: int
    timestamp: Optional[str]
    value: float
    lower_bound: float
    upper_bound: float


@dataclass
class ForecastResult:
    method: str
    trend: str          # UPWARD | DOWNWARD | STABLE
    trend_slope: float
    r_squared: float
    forecast_points: list[ForecastPoint]
    confidence: float


class TrendForecaster:

    def forecast(
        self,
        values: list[float],
        steps: int = 10,
        timestamps: Optional[list[str]] = None,
    ) -> ForecastResult:
        if len(values) < 3:
            return ForecastResult("insufficient_data", "STABLE", 0, 0, [], 0)

        n = len(values)
        x = list(range(n))
        x_mean = sum(x) / n
        y_mean = sum(values) / n

        numerator = sum((x[i] - x_mean) * (values[i] - y_mean) for i in range(n))
        denominator = sum((x[i] - x_mean) ** 2 for i in range(n))
        slope = numerator / denominator if denominator != 0 else 0
        intercept = y_mean - slope * x_mean

        ss_res = sum((values[i] - (slope * x[i] + intercept)) ** 2 for i in range(n))
        ss_tot = sum((values[i] - y_mean) ** 2 for i in range(n))
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

        residuals = [abs(values[i] - (slope * x[i] + intercept)) for i in range(n)]
        mae = sum(residuals) / n
        confidence_interval = mae * 1.96

        trend = "UPWARD" if slope > y_mean * 0.01 else "DOWNWARD" if slope < -y_mean * 0.01 else "STABLE"
        confidence = min(1.0, max(0.0, r_squared))

        forecast_points = []
        for step in range(1, steps + 1):
            future_x = n - 1 + step
            predicted = slope * future_x + intercept
            forecast_points.append(ForecastPoint(
                step=step,
                timestamp=f"T+{step}",
                value=round(predicted, 4),
                lower_bound=round(predicted - confidence_interval, 4),
                upper_bound=round(predicted + confidence_interval, 4),
            ))

        return ForecastResult(
            method="linear_regression",
            trend=trend,
            trend_slope=round(slope, 6),
            r_squared=round(r_squared, 4),
            forecast_points=forecast_points,
            confidence=round(confidence, 4),
        )

    def moving_average(self, values: list[float], window: int = 3) -> list[float]:
        if len(values) < window:
            return values
        return [
            round(sum(values[i:i+window]) / window, 4)
            for i in range(len(values) - window + 1)
        ]
