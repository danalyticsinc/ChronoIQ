"""ChronoIQ — AI Narrative Generator. Turns anomaly + forecast data into business language."""
import os, anthropic, json, re
from app.detectors.anomaly_detector import AnomalyReport
from app.forecasters.trend_forecaster import ForecastResult


class AINarrativeEngine:
    MODEL = "claude-opus-4-6"

    def __init__(self):
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY not set.")
        self.client = anthropic.Anthropic(api_key=api_key)

    def generate(self, anomaly_report: AnomalyReport, forecast: ForecastResult, metric_name: str = "metric") -> str:
        prompt = f"""You are a business intelligence analyst. Write a 3-4 sentence narrative about this time series data for an executive audience. Be direct and specific.

Metric: {metric_name}
Series length: {anomaly_report.series_length} data points
Mean: {anomaly_report.mean}, Std Dev: {anomaly_report.std_dev}
Anomalies detected: {len(anomaly_report.anomalies)} ({anomaly_report.anomaly_rate}% of data)
Critical anomalies: {len([a for a in anomaly_report.anomalies if a.severity == 'CRITICAL'])}
Trend: {forecast.trend} (slope: {forecast.trend_slope}, R²: {forecast.r_squared})
Forecast next 5 values: {[p.value for p in forecast.forecast_points[:5]]}

Write a business narrative with: (1) current state, (2) anomaly assessment, (3) outlook."""

        message = self.client.messages.create(
            model=self.MODEL,
            max_tokens=512,
            messages=[{"role": "user", "content": prompt}],
        )
        return message.content[0].text
