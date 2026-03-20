"""
FastAPI backend — exposes the pipeline as REST endpoints.
Run: uvicorn api.server:app --reload --port 8000
"""

import json
import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

# Add parent dir to path so pipeline imports work
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from engine import run_pipeline, ResearchResult

app = FastAPI(title="Semantic Research Engine", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    query: str
    intent: dict
    patterns: list[dict]
    summary: str
    posts: list[dict]
    total_found: int


def result_to_response(result: ResearchResult) -> QueryResponse:
    return QueryResponse(
        query=result.query,
        intent=result.intent,
        patterns=result.patterns,
        summary=result.summary,
        total_found=len(result.posts),
        posts=[
            {
                "text": p.text[:600],
                "url": p.url,
                "platform": p.platform,
                "author": p.author,
                "relevance_score": round(p.relevance_score, 2),
                "extracted": p.extracted,
            }
            for p in result.posts[:20]
        ],
    )


@app.post("/research", response_model=QueryResponse)
async def research(req: QueryRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    try:
        result = await run_pipeline(req.query)
        return result_to_response(result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health():
    return {"status": "ok"}
