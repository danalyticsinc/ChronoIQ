"""ChronoIQ — FastAPI router."""
import os
from fastapi import APIRouter, HTTPException, Query
from app.detectors.anomaly_detector import AnomalyDetector
from app.forecasters.trend_forecaster import TrendForecaster

router = APIRouter()
detector = AnomalyDetector()
forecaster = TrendForecaster()


@router.post("/analyze")
async def analyze(payload: dict, ai: bool = Query(default=False)):
    values = payload.get("values", [])
    timestamps = payload.get("timestamps")
    metric_name = payload.get("metric", "metric")
    steps = min(payload.get("forecast_steps", 10), 50)

    if not values or len(values) < 4:
        raise HTTPException(400, "Provide at least 4 numeric values.")

    anomalies = detector.detect(values, timestamps)
    forecast = forecaster.forecast(values, steps=steps, timestamps=timestamps)
    ma = forecaster.moving_average(values)

    ai_narrative = None
    if ai and os.environ.get("ANTHROPIC_API_KEY"):
        try:
            from app.services.ai_narrative import AINarrativeEngine
            engine = AINarrativeEngine()
            ai_narrative = engine.generate(anomalies, forecast, metric_name)
        except Exception:
            pass

    return {
        "metric": metric_name,
        "series_length": anomalies.series_length,
        "statistics": {"mean": anomalies.mean, "std_dev": anomalies.std_dev, "min": anomalies.min_val, "max": anomalies.max_val},
        "anomalies": {
            "count": len(anomalies.anomalies),
            "rate_pct": anomalies.anomaly_rate,
            "items": [{"index": a.index, "timestamp": a.timestamp, "value": a.value, "severity": a.severity, "z_score": a.deviation_score} for a in anomalies.anomalies],
        },
        "forecast": {
            "trend": forecast.trend,
            "confidence": forecast.confidence,
            "r_squared": forecast.r_squared,
            "points": [{"step": p.step, "value": p.value, "lower": p.lower_bound, "upper": p.upper_bound} for p in forecast.forecast_points],
        },
        "moving_average": ma,
        "ai_narrative": ai_narrative,
    }


@router.get("/demo")
async def demo():
    import math, random
    random.seed(42)
    values = [100 + 10 * math.sin(i * 0.5) + random.gauss(0, 2) for i in range(30)]
    values[10] = 180.0
    values[20] = 25.0
    anomalies = detector.detect(values)
    forecast = forecaster.forecast(values, steps=5)
    return {
        "demo": True,
        "series": [round(v, 2) for v in values],
        "anomalies_detected": len(anomalies.anomalies),
        "anomaly_indices": [a.index for a in anomalies.anomalies],
        "trend": forecast.trend,
        "next_5_forecast": [p.value for p in forecast.forecast_points[:5]],
    }
