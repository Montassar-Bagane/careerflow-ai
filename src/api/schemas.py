"""
Pydantic schemas for the FastAPI endpoints.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Incoming chat message from the user."""

    message: str = Field(..., min_length=1, description="User message text")
    thread_id: str = Field(
        default="default",
        description="Conversation thread ID for multi-turn persistence",
    )

    # Optional user profile context
    user_name: str | None = None
    target_role: str | None = None
    target_industry: str | None = None
    user_skills: list[str] | None = None
    user_experience_years: int | None = None

    # Optional job/company context
    target_company: str | None = None
    target_job_description: str | None = None
    resume_text: str | None = None


class ChatResponse(BaseModel):
    """Response from the multi-agent system."""

    response: str = Field(..., description="AI response text")
    intent: str = Field(default="general_chat", description="Classified intent")
    agent: str = Field(default="", description="Which agent handled the request")
    agent_logs: list[str] = Field(default_factory=list, description="Agent execution logs")
    thread_id: str = Field(default="default")


class ResumeUploadResponse(BaseModel):
    """Response after uploading and parsing a resume."""

    text: str = Field(..., description="Extracted resume text")
    char_count: int = Field(..., description="Number of characters extracted")
    filename: str = Field(..., description="Original filename")


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "ok"
    version: str = "0.1.0"
    agents: list[str] = Field(default_factory=lambda: [
        "resume_analyzer",
        "resume_optimizer",
        "job_market",
        "interview_coach",
        "skills_gap",
        "cover_letter",
    ])
