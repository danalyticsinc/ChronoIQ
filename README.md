# ChronoIQ

> **Time series anomaly detection and forecasting with AI-generated business narratives** — detects outliers using Z-score + IQR, forecasts trends with linear regression, and generates executive-ready insights via Claude AI.

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Claude AI](https://img.shields.io/badge/Anthropic_Claude-AI_Narratives-8B5CF6)](https://anthropic.com)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](https://docker.com)

---

## What It Does

| Feature | Detail |
|---|---|
| **Anomaly Detection** | Z-score + IQR dual-method detection with CRITICAL/HIGH/MEDIUM/LOW severity |
| **Trend Forecasting** | Linear regression forecasting with confidence intervals |
| **Moving Averages** | Configurable window smoothing |
| **Statistical Profiling** | Mean, std dev, min, max, anomaly rate |
| **AI Business Narratives** | Claude AI translates raw data into executive summaries |
| **Zero Dependencies** | Pure Python math — no pandas, no statsmodels, no prophet |
| **REST API** | FastAPI with Swagger docs |

---

## Quick Start

```bash
# Docker
export ANTHROPIC_API_KEY=sk-ant-...
docker build -t chronoiq . && docker run -p 8000:8000 -e ANTHROPIC_API_KEY chronoiq

# Local
pip install -r requirements.txt
uvicorn app.main:app --reload
```

## API Reference

```bash
# Analyze time series
curl -X POST http://localhost:8000/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "values": [100, 102, 98, 101, 250, 99, 103, 97, 102, 100],
    "metric": "daily_revenue",
    "forecast_steps": 5
  }'

# With AI narrative
curl -X POST "http://localhost:8000/api/v1/analyze?ai=true" \
  -H "Content-Type: application/json" \
  -d '{"values": [100,102,98,101,250,99], "metric": "sales"}'

# Demo
curl http://localhost:8000/api/v1/demo
```

---

## Built By

Discovery Analytics Inc.
