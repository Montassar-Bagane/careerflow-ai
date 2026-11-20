"""
Shared state definition for the LangGraph workflow.

Every node reads from and writes to this TypedDict.
LangGraph automatically tracks changes and handles checkpointing.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal
from operator import add

from typing_extensions import TypedDict
from langgraph.graph import MessagesState


# ── Intent types the router can classify ────────────────────────
AgentIntent = Literal[
    "resume_analyze",
    "resume_optimize",
    "job_search",
    "interview_prep",
    "skills_gap",
    "cover_letter",
    "general_chat",
]


class CareerFlowState(MessagesState):
    """Global state shared across all agents in the graph.

    Extends MessagesState (which provides a `messages` list)
    with career-specific fields.
    """

    # ── Routing ─────────────────────────────────────────────────
    intent: AgentIntent | str
    current_agent: str

    # ── User profile (persisted across turns) ──────────────────
    user_name: str
    user_skills: list[str]
    user_experience_years: int
    target_role: str
    target_industry: str

    # ── Resume data ────────────────────────────────────────────
    resume_text: str                        # Raw extracted text
    resume_structured: dict[str, Any]       # Parsed sections
    resume_score: float                     # ATS compatibility 0-100
    resume_feedback: list[str]              # List of improvement tips

    # ── Job search results ─────────────────────────────────────
    job_listings: list[dict[str, Any]]      # Matched jobs
    job_match_scores: list[float]           # Compatibility scores

    # ── Interview ──────────────────────────────────────────────
    interview_questions: list[str]
    interview_answers: list[str]
    interview_feedback: list[str]
    interview_score: float

    # ── Skills gap ─────────────────────────────────────────────
    missing_skills: list[str]
    learning_resources: list[dict[str, Any]]

    # ── Cover letter ───────────────────────────────────────────
    cover_letter_draft: str
    target_company: str
    target_job_description: str

    # ── Control flow ───────────────────────────────────────────
    retry_count: int
    needs_human_review: bool
    error: str | None

    # ── Accumulated agent logs (append-only) ───────────────────
    agent_logs: Annotated[list[str], add]
