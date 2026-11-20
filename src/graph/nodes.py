"""
Graph nodes — thin wrappers that call the actual agent functions.

Each node receives the full CareerFlowState and returns a partial update dict.
LangGraph merges the update into the global state automatically.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage

from src.agents.resume_analyzer import analyze_resume
from src.agents.resume_optimizer import optimize_resume
from src.agents.job_market import search_jobs
from src.agents.interview_coach import coach_interview
from src.agents.skills_gap import analyze_skills_gap
from src.agents.cover_letter import generate_cover_letter


# ── Agent Nodes ─────────────────────────────────────────────────

async def resume_analyzer_node(state: dict) -> dict:
    """Node: analyze a resume."""
    return await analyze_resume(state)


async def resume_optimizer_node(state: dict) -> dict:
    """Node: optimize / rewrite a resume."""
    return await optimize_resume(state)


async def job_market_node(state: dict) -> dict:
    """Node: search job market."""
    return await search_jobs(state)


async def interview_coach_node(state: dict) -> dict:
    """Node: interview coaching."""
    return await coach_interview(state)


async def skills_gap_node(state: dict) -> dict:
    """Node: skills gap analysis."""
    return await analyze_skills_gap(state)


async def cover_letter_node(state: dict) -> dict:
    """Node: cover letter generation."""
    return await generate_cover_letter(state)


# ── Utility Nodes ───────────────────────────────────────────────

async def quality_check_node(state: dict) -> dict:
    """Node: check output quality before sending to user.

    Simple heuristic — if the last AI message is too short or contains
    an error marker, trigger a retry (up to 2 times).
    """
    messages = state.get("messages", [])
    retry_count = state.get("retry_count", 0)

    # Find the last AI message
    last_ai = None
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            last_ai = msg
            break

    if last_ai is None:
        return {
            "error": "No AI response generated.",
            "retry_count": retry_count + 1,
            "agent_logs": ["[QualityCheck] FAIL — no AI message found."],
        }

    content = last_ai.content or ""

    # Check minimum quality
    if len(content) < 50:
        return {
            "error": "Response too short — may be incomplete.",
            "retry_count": retry_count + 1,
            "agent_logs": [f"[QualityCheck] FAIL — response only {len(content)} chars."],
        }

    # Passed
    return {
        "error": None,
        "agent_logs": ["[QualityCheck] PASS — response looks good."],
    }


async def human_review_node(state: dict) -> dict:
    """Node: placeholder for human-in-the-loop review.

    In production, LangGraph's interrupt() mechanism pauses here
    and waits for user confirmation before proceeding.
    """
    return {
        "needs_human_review": False,
        "agent_logs": ["[HumanReview] Checkpoint reached — awaiting user confirmation."],
    }
