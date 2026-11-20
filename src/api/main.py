"""
FastAPI application entry point for CareerFlow AI.

Run with:
    uvicorn src.api.main:app --reload --port 8000
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.config import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle events."""
    cfg = get_settings()

    # Set LangSmith env vars if configured
    if cfg.has_langsmith:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_API_KEY"] = cfg.langsmith_api_key
        os.environ["LANGCHAIN_PROJECT"] = cfg.langsmith_project

    print("🚀 CareerFlow AI is starting up...")
    print(f"   Groq API:    {'✅ configured' if cfg.has_groq else '❌ not set (using Ollama)'}")
    print(f"   LangSmith:   {'✅ tracing on' if cfg.has_langsmith else '⚠️  tracing off'}")
    print(f"   Tavily:      {'✅ web search on' if cfg.has_tavily else '⚠️  web search off'}")
    print(f"   Qdrant:      {cfg.qdrant_url}")
    print(f"   API:         http://{cfg.api_host}:{cfg.api_port}")
    print()

    yield  # App is running

    print("👋 CareerFlow AI shutting down.")


app = FastAPI(
    title="CareerFlow AI",
    description=(
        "Multi-Agent Career Intelligence Platform — "
        "6 AI agents orchestrated via LangGraph for resume analysis, "
        "optimization, job search, interview prep, skills gap analysis, "
        "and cover letter generation."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

# CORS — allow Streamlit / Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount routes
from src.api.routes import router  # noqa: E402

app.include_router(router, prefix="/api/v1")


# Root redirect to docs
@app.get("/")
async def root():
    return {
        "app": "CareerFlow AI",
        "version": "0.1.0",
        "docs": "/docs",
        "health": "/api/v1/health",
    }
