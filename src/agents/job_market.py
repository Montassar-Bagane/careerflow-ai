"""
Job Market Intelligence Agent — Searches and matches job opportunities.

Responsibilities:
  • Search for relevant jobs based on user profile
  • Analyze job descriptions for key requirements
  • Score job-candidate compatibility
  • Track market trends and in-demand skills
"""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

from src.agents._helpers import (
    get_latest_user_message,
    parse_llm_json,
    safe_qdrant_search_async,
)
from src.llm import get_llm

SYSTEM_PROMPT = """You are a Job Market Intelligence Analyst specializing in the tech industry.

Given a candidate profile and user question, your job is to:
1. **Directly answer** the user's specific question (e.g., target roles, market positioning, regions, or internship strategy) without inventing or citing external job-posting URLs.
2. **Identify ideal job titles** they should target.
3. **Provide concise market insights** — trending skills, demand level, market summary.
4. **Score compatibility** between the candidate and relevant target roles.

Candidate Profile:
- Name: {user_name}
- Skills: {user_skills}
- Experience: {experience_years} years
- Target Role: {target_role}
- Target Industry: {target_industry}

Respond with concise valid JSON (keep total response under 600 tokens, max 3 job_matches, and 1-2 short sentences for strategic_advice):
{{
  "direct_answer": "Direct, concise answer to the user's request (no external URLs)",
  "recommended_titles": ["Job Title 1", "Job Title 2", "Job Title 3"],
  "market_insights": {{
    "trending_skills": ["..."],
    "demand_level": "high/medium/low",
    "market_summary": "Brief 2-sentence market analysis"
  }},
  "job_matches": [
    {{
      "title": "Job Title",
      "company_type": "Startup / Enterprise / Consulting",
      "match_score": 85,
      "matching_skills": ["..."],
      "missing_requirements": ["..."],
      "recommendation": "1 short sentence on why this fits"
    }}
  ],
  "strategic_advice": "1-2 concise, complete sentences of actionable advice."
}}"""


def build_job_market_chain():
    """Build the job market intelligence chain."""
    llm = get_llm(purpose="general", temperature=0.2)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{query}"),
    ])

    return prompt | llm


async def search_jobs(state: dict) -> dict:
    """LangGraph node: analyze job market for user profile.

    Reads: user_name, user_skills, user_experience_years, target_role, target_industry
    Writes: job_listings, messages, agent_logs
    """
    user_name = state.get("user_name", "Candidate")
    user_skills = state.get("user_skills", [])
    experience = state.get("user_experience_years", 0)
    target_role = state.get("target_role", "AI Engineer")
    target_industry = state.get("target_industry", "Technology")

    user_query = get_latest_user_message(state)
    base_query = user_query or f"Find job opportunities for a {target_role} in {target_industry}"

    # Gather Qdrant RAG context when available
    rag_hits = await safe_qdrant_search_async(base_query, namespace="job_descriptions", top_k=3)

    enriched_query = base_query
    if rag_hits:
        formatted_rag = "\n".join(f"- {h.get('text', '')[:300]}" for h in rag_hits)
        enriched_query = f"{base_query}\n\nStored Job Descriptions (Qdrant):\n{formatted_rag}"

    chain = build_job_market_chain()

    response = await chain.ainvoke({
        "user_name": user_name,
        "user_skills": ", ".join(user_skills) if user_skills else "Not specified",
        "experience_years": experience,
        "target_role": target_role,
        "target_industry": target_industry,
        "query": enriched_query,
    })

    parsed = parse_llm_json(response.content)
    job_matches = parsed.get("job_matches", []) if parsed else []

    return {
        "job_listings": job_matches,
        "current_agent": "job_market",
        "agent_logs": [
            f"[JobMarket] Market analysis complete for role: {target_role} (rag={len(rag_hits)})"
        ],
        "messages": [response],
    }
