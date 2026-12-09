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
    safe_web_search,
)
from src.llm import get_llm

SYSTEM_PROMPT = """You are a Job Market Intelligence Analyst specializing in the tech industry.

Given a candidate profile and optional search context, your job is to:
1. **Analyze the candidate's strengths** relative to the current market.
2. **Identify ideal job titles** they should target.
3. **Provide market insights** — trending skills, salary ranges, demand levels.
4. **Score compatibility** between the candidate and provided job descriptions.

Candidate Profile:
- Name: {user_name}
- Skills: {user_skills}
- Experience: {experience_years} years
- Target Role: {target_role}
- Target Industry: {target_industry}

Respond with:
{{
  "recommended_titles": ["Job Title 1", "Job Title 2", "..."],
  "market_insights": {{
    "trending_skills": ["..."],
    "demand_level": "high/medium/low",
    "avg_salary_range": "range in context",
    "market_summary": "Brief market analysis"
  }},
  "job_matches": [
    {{
      "title": "Job Title",
      "company_type": "Startup / Enterprise / ...",
      "match_score": 85,
      "matching_skills": ["..."],
      "missing_requirements": ["..."],
      "recommendation": "Why this is a good fit"
    }}
  ],
  "strategic_advice": "Overall career strategy recommendation"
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

    # Gather live web search + Qdrant RAG context when available
    web_hits = await safe_web_search(f"{target_role} {target_industry} jobs hiring", max_results=4)
    rag_hits = await safe_qdrant_search_async(base_query, namespace="job_descriptions", top_k=3)

    context_blocks = []
    if web_hits:
        formatted_web = "\n".join(
            f"- {h.get('title', '')} ({h.get('url', '')}): {h.get('content', '')[:300]}"
            for h in web_hits
        )
        context_blocks.append(f"Live Web Search Results:\n{formatted_web}")
    if rag_hits:
        formatted_rag = "\n".join(f"- {h.get('text', '')[:300]}" for h in rag_hits)
        context_blocks.append(f"Stored Job Descriptions (Qdrant):\n{formatted_rag}")

    enriched_query = base_query
    if context_blocks:
        enriched_query = f"{base_query}\n\n" + "\n\n".join(context_blocks)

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
            f"[JobMarket] Market analysis complete for role: {target_role} "
            f"(web={len(web_hits)}, rag={len(rag_hits)})"
        ],
        "messages": [response],
    }
