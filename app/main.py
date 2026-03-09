"""ChronoIQ — FastAPI entry point."""
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routers.timeseries import router

app = FastAPI(title="ChronoIQ", description="Time series anomaly detection and forecasting with AI-generated business narratives.", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(router, prefix="/api/v1", tags=["timeseries"])

@app.get("/health")
def health():
    return {"status": "ok", "version": "1.0.0", "ai_enabled": bool(os.environ.get("ANTHROPIC_API_KEY"))}

@app.get("/")
def root():
    return {"name": "ChronoIQ", "docs": "/docs"}
