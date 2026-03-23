"""
FastAPI Backend for the Social Media Post Analyzer.

Endpoints:
    POST /analyze  → fake-news label + virality score
    GET  /health   → liveness check

Run:
    cd project/
    uvicorn api.main:app --reload --port 8000
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, field_validator

from model.inference import predict
from utils.virality   import compute_virality

app = FastAPI(title="Social Media Post Analyzer", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend static files
FRONTEND_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


# ─── Schemas ───────────────────────────────────────────────────────────────────
class AnalyzeRequest(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def text_not_empty(cls, v):
        if not v.strip():
            raise ValueError("text must not be empty")
        return v


class FakeNewsResult(BaseModel):
    label:      str
    confidence: float

class ViralityResult(BaseModel):
    score:    float
    category: str

class AnalyzeResponse(BaseModel):
    fake_news: FakeNewsResult
    virality:  ViralityResult
    warning:   str | None = None


# ─── Routes ────────────────────────────────────────────────────────────────────
@app.get("/", include_in_schema=False)
def serve_frontend():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest):
    try:
        fn_result = predict(req.text)
        vr_result = compute_virality(req.text)

        warning = None
        if fn_result["label"] == "Fake" and vr_result["category"] == "High":
            warning = "⚠️ This post is likely FAKE and highly viral — handle with caution!"

        return AnalyzeResponse(
            fake_news = FakeNewsResult(**fn_result),
            virality  = ViralityResult(**vr_result),
            warning   = warning,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal error: {e}")
