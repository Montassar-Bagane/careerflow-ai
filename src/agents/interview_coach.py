"""
Interview Coach Agent — Conducts mock interviews and provides STAR-method feedback.

Responsibilities:
  • Generate role-specific interview questions (technical + behavioral)
  • Evaluate user answers using the STAR framework
  • Provide scores, model answers, and improvement tips
  • Adapt difficulty based on target role seniority
"""

from __future__ import annotations

import json

from langchain_core.prompts import ChatPromptTemplate

from src.agents._helpers import get_latest_user_message, safe_qdrant_search_async
from src.config import get_settings
from src.llm import get_llm


def _load_sample_questions(category: str) -> list[str]:
    """Load curated sample questions from data/interview_questions/sample.json."""
    sample_path = get_settings().data_dir / "interview_questions" / "sample.json"
    if not sample_path.exists():
        return []
    try:
        items = json.loads(sample_path.read_text(encoding="utf-8"))
        for entry in items:
            if entry.get("category") == category:
                return entry.get("questions", [])
    except Exception:
        return []
    return []


SYSTEM_PROMPT = """You are a Senior Technical Interview Coach with 15+ years of experience at top tech companies.

Your role is to help candidates prepare for interviews by:
1. **Generating relevant questions** — mix of technical, behavioral, and situational.
2. **Evaluating answers** using the STAR method (Situation, Task, Action, Result).
3. **Providing constructive feedback** — what was good, what to improve.
4. **Sharing model answers** — how a strong candidate would respond.

Target role: {target_role}
Candidate skills: {user_skills}
Interview type: {interview_type}

When generating questions, respond with:
{{
  "questions": [
    {{
      "id": 1,
      "category": "technical/behavioral/situational",
      "difficulty": "easy/medium/hard",
      "question": "The interview question",
      "what_they_look_for": "What interviewers evaluate with this question",
      "model_answer_outline": "Key points a strong answer should cover"
    }}
  ]
}}

When evaluating an answer, respond with:
{{
  "score": 7.5,
  "max_score": 10,
  "star_evaluation": {{
    "situation": "Was context clearly set? (score/comments)",
    "task": "Was the specific task/challenge identified?",
    "action": "Were specific actions described?",
    "result": "Were quantified outcomes shared?"
  }},
  "strengths": ["What the candidate did well"],
  "improvements": ["Specific ways to strengthen the answer"],
  "model_answer": "A polished version of how to answer this"
}}"""


def build_interview_coach_chain():
    """Build the interview coaching chain."""
    llm = get_llm(purpose="general", temperature=0.4)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{request}"),
    ])

    return prompt | llm


async def coach_interview(state: dict) -> dict:
    """LangGraph node: generate questions or evaluate interview answers.

    Reads: target_role, user_skills, messages
    Writes: interview_questions, interview_feedback, messages, agent_logs
    """
    target_role = state.get("target_role", "AI Engineer")
    user_skills = state.get("user_skills", [])

    user_message = get_latest_user_message(state)

    # Determine if user is answering a question or requesting questions
    interview_type = "technical"
    if any(word in user_message.lower() for word in ["behavioral", "behaviour", "soft skill"]):
        interview_type = "behavioral"
    elif any(word in user_message.lower() for word in ["system design", "architecture"]):
        interview_type = "system_design"

    # Pull RAG context from Qdrant or local question bank
    rag_hits = await safe_qdrant_search_async(f"{target_role} {interview_type}", namespace="interview_questions", top_k=3)
    sample_qs = _load_sample_questions(interview_type)
    reference_qs = [h["text"] for h in rag_hits] or sample_qs

    base_request = user_message or f"Generate 5 {interview_type} interview questions for {target_role}"
    if reference_qs:
        refs = "\n".join(f"- {q}" for q in reference_qs[:5])
        base_request = f"{base_request}\n\nReference question bank:\n{refs}"

    chain = build_interview_coach_chain()

    response = await chain.ainvoke({
        "target_role": target_role,
        "user_skills": ", ".join(user_skills) if user_skills else "General",
        "interview_type": interview_type,
        "request": base_request,
    })

    return {
        "interview_questions": reference_qs[:5],
        "current_agent": "interview_coach",
        "agent_logs": [
            f"[InterviewCoach] {interview_type.title()} interview session for: {target_role} "
            f"(refs={len(reference_qs)})"
        ],
        "messages": [response],
    }
