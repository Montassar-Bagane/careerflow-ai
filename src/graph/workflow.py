"""
Main LangGraph workflow — compiles the full multi-agent state machine.

This is the heart of CareerFlow AI:
  User Input → Router → Agent → Quality Check → Response
                  ↑                    |
                  └── retry (max 2) ───┘

Usage:
    from src.graph.workflow import build_graph

    graph = build_graph()
    result = await graph.ainvoke({"messages": [HumanMessage(content="...")]})
"""

from __future__ import annotations

from langchain_core.messages import AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from src.graph.state import CareerFlowState
from src.graph.nodes import (
    resume_analyzer_node,
    resume_optimizer_node,
    job_market_node,
    interview_coach_node,
    skills_gap_node,
    cover_letter_node,
    quality_check_node,
)
from src.graph.edges import router_node, route_by_intent, should_retry
from src.llm import get_llm


# ── General Chat Handler ────────────────────────────────────────

async def general_chat_node(state: dict) -> dict:
    """Handle general conversation that doesn't map to a specific agent."""
    llm = get_llm(purpose="fast", temperature=0.7)

    messages = state.get("messages", [])

    # Find user message
    user_msg = ""
    for msg in reversed(messages):
        if hasattr(msg, "type") and msg.type == "human":
            user_msg = msg.content
            break

    from langchain_core.messages import SystemMessage, HumanMessage

    response = await llm.ainvoke([
        SystemMessage(content=(
            "You are CareerFlow AI, a friendly multi-agent career coaching assistant. "
            "You help with resume analysis, resume optimization, job searching, "
            "interview preparation, skills gap analysis, and cover letter writing. "
            "If the user's request is vague, briefly explain what you can do and ask "
            "how you can help. Be warm, encouraging, and concise. "
            "You're talking to engineering students in Tunisia looking for PFE internships."
        )),
        HumanMessage(content=user_msg or "Hello!"),
    ])

    return {
        "current_agent": "general_chat",
        "agent_logs": ["[GeneralChat] Handled general conversation."],
        "messages": [response],
    }


# ── Graph Builder ───────────────────────────────────────────────

def build_graph(checkpointer=None):
    """Build and compile the full CareerFlow AI multi-agent graph.

    Args:
        checkpointer: Optional LangGraph checkpointer for persistence.
                      Defaults to MemorySaver (in-memory, good for dev).

    Returns:
        Compiled LangGraph StateGraph ready to invoke.
    """
    # Create the graph with our state schema
    graph = StateGraph(CareerFlowState)

    # ── Add all nodes ───────────────────────────────────────────
    graph.add_node("router", router_node)
    graph.add_node("resume_analyzer", resume_analyzer_node)
    graph.add_node("resume_optimizer", resume_optimizer_node)
    graph.add_node("job_market", job_market_node)
    graph.add_node("interview_coach", interview_coach_node)
    graph.add_node("skills_gap", skills_gap_node)
    graph.add_node("cover_letter", cover_letter_node)
    graph.add_node("general_chat", general_chat_node)
    graph.add_node("quality_check", quality_check_node)

    # ── Entry point ─────────────────────────────────────────────
    graph.add_edge(START, "router")

    # ── Router → Agent (conditional) ────────────────────────────
    graph.add_conditional_edges(
        "router",
        route_by_intent,
        {
            "resume_analyzer": "resume_analyzer",
            "resume_optimizer": "resume_optimizer",
            "job_market": "job_market",
            "interview_coach": "interview_coach",
            "skills_gap": "skills_gap",
            "cover_letter": "cover_letter",
            "general_chat": "general_chat",
        },
    )

    # ── Agent → Quality Check ───────────────────────────────────
    graph.add_edge("resume_analyzer", "quality_check")
    graph.add_edge("resume_optimizer", "quality_check")
    graph.add_edge("job_market", "quality_check")
    graph.add_edge("interview_coach", "quality_check")
    graph.add_edge("skills_gap", "quality_check")
    graph.add_edge("cover_letter", "quality_check")
    graph.add_edge("general_chat", "quality_check")

    # ── Quality Check → Retry or Finish ─────────────────────────
    graph.add_conditional_edges(
        "quality_check",
        should_retry,
        {
            "retry": "router",
            "finish": END,
        },
    )

    # ── Compile with checkpointer ───────────────────────────────
    if checkpointer is None:
        checkpointer = MemorySaver()

    compiled = graph.compile(checkpointer=checkpointer)

    return compiled


def get_graph():
    """Get the default compiled graph (singleton-ish for the API)."""
    return build_graph()
