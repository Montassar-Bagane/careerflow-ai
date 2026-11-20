"""
Conditional edges — routing logic for the LangGraph state machine.

The router classifies user intent and directs to the right agent.
Quality-check edges decide whether to retry or finalize.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate

from src.llm import get_llm
from src.graph.state import AgentIntent


# ── Intent Classification Prompt ────────────────────────────────

ROUTER_PROMPT = """You are an intent classifier for a career coaching AI platform.

Given a user message, classify it into exactly ONE of these categories:
- resume_analyze  → user wants to analyze, review, or score their resume
- resume_optimize → user wants to improve, rewrite, or optimize their resume
- job_search      → user wants to find jobs, understand the market, or get job recommendations
- interview_prep  → user wants to practice interviews, get questions, or evaluate answers
- skills_gap      → user wants to know what skills they're missing or need to learn
- cover_letter    → user wants to write or improve a cover letter
- general_chat    → general conversation, greetings, or unclear intent

Respond with ONLY the category name, nothing else.

User message: {message}"""


async def classify_intent(message: str) -> str:
    """Classify user message into an agent intent."""
    llm = get_llm(purpose="router", temperature=0.0)

    prompt = ChatPromptTemplate.from_messages([
        ("human", ROUTER_PROMPT),
    ])

    chain = prompt | llm
    response = await chain.ainvoke({"message": message})
    intent = response.content.strip().lower().replace('"', "").replace("'", "")

    # Validate intent
    valid_intents = {
        "resume_analyze", "resume_optimize", "job_search",
        "interview_prep", "skills_gap", "cover_letter", "general_chat",
    }

    if intent not in valid_intents:
        # Fuzzy match
        for valid in valid_intents:
            if valid in intent:
                return valid
        return "general_chat"

    return intent


async def router_node(state: dict) -> dict:
    """Router node: classify intent and set routing state.

    This runs BEFORE the conditional edge so the edge function
    can simply read `state["intent"]`.
    """
    messages = state.get("messages", [])

    # Find the latest human message
    user_message = ""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            user_message = msg.content
            break

    if not user_message:
        return {
            "intent": "general_chat",
            "current_agent": "router",
            "agent_logs": ["[Router] No user message found — defaulting to general_chat."],
        }

    intent = await classify_intent(user_message)

    return {
        "intent": intent,
        "current_agent": "router",
        "agent_logs": [f"[Router] Classified intent: '{intent}' from: '{user_message[:80]}...'"],
    }


# ── Edge Functions (read state, return node name) ───────────────

def route_by_intent(state: dict) -> str:
    """Conditional edge: route to the correct agent node based on classified intent."""
    intent = state.get("intent", "general_chat")

    routing_map = {
        "resume_analyze": "resume_analyzer",
        "resume_optimize": "resume_optimizer",
        "job_search": "job_market",
        "interview_prep": "interview_coach",
        "skills_gap": "skills_gap",
        "cover_letter": "cover_letter",
        "general_chat": "general_chat",
    }

    return routing_map.get(intent, "general_chat")


def should_retry(state: dict) -> str:
    """Conditional edge after quality check: retry or finish."""
    error = state.get("error")
    retry_count = state.get("retry_count", 0)

    if error and retry_count < 2:
        # Retry — go back to router
        return "retry"
    # Either passed or max retries reached
    return "finish"
