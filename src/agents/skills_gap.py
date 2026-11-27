"""
Skills Gap Analyzer Agent — Identifies missing skills and recommends learning paths.

Responsibilities:
  • Compare user skills against target role requirements
  • Identify critical gaps vs. nice-to-have gaps
  • Recommend free learning resources (courses, tutorials, projects)
  • Prioritize by impact and learning time
"""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

from src.agents._helpers import get_latest_user_message, parse_llm_json
from src.llm import get_llm
from src.tools.skill_matcher import match_skills


SYSTEM_PROMPT = """You are a Career Development Strategist specializing in AI/Tech skills mapping.

Analyze the gap between a candidate's current skills and their target role requirements.

Candidate Profile:
- Current Skills: {user_skills}
- Experience: {experience_years} years
- Target Role: {target_role}
- Target Industry: {target_industry}

Your analysis must include:
1. **Skills Inventory** — categorize current skills as "strong", "moderate", "beginner".
2. **Gap Analysis** — what's missing for the target role.
3. **Priority Matrix** — rank missing skills by: (a) job requirement frequency, (b) learning difficulty, (c) impact on hireability.
4. **Learning Roadmap** — specific, free resources for each gap.

Respond in this format:
{{
  "current_skill_assessment": [
    {{"skill": "Python", "level": "strong", "relevance": "critical"}},
    ...
  ],
  "missing_skills": [
    {{
      "skill": "Kubernetes",
      "priority": "high/medium/low",
      "reason": "Required in 70% of job postings for this role",
      "estimated_learning_time": "2-4 weeks",
      "free_resources": [
        {{"name": "Resource name", "url": "https://...", "type": "course/tutorial/project"}}
      ]
    }}
  ],
  "quick_wins": ["Skills you can add to your resume within 1 week"],
  "90_day_plan": {{
    "month_1": "Focus area and goals",
    "month_2": "Focus area and goals",
    "month_3": "Focus area and goals"
  }},
  "career_readiness_score": 65
}}"""


def build_skills_gap_chain():
    """Build the skills gap analysis chain."""
    llm = get_llm(purpose="general", temperature=0.1)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{query}"),
    ])

    return prompt | llm


async def analyze_skills_gap(state: dict) -> dict:
    """LangGraph node: analyze skills gap for user profile.

    Reads: user_skills, user_experience_years, target_role, target_industry
    Writes: missing_skills, learning_resources, messages, agent_logs
    """
    user_skills = state.get("user_skills", [])
    experience = state.get("user_experience_years", 0)
    target_role = state.get("target_role", "AI Engineer")
    target_industry = state.get("target_industry", "Technology")

    user_query = get_latest_user_message(state)

    # Deterministic skill match baseline for common AI/Tech roles
    role_baseline_skills = {
        "ai engineer": ["Python", "Machine Learning", "Deep Learning", "LangChain", "LangGraph", "Docker", "FastAPI", "SQL"],
        "data scientist": ["Python", "SQL", "Machine Learning", "Pandas", "Scikit-Learn", "Docker"],
        "backend engineer": ["Python", "FastAPI", "SQL", "Docker", "Kubernetes", "CI/CD"],
    }
    expected = role_baseline_skills.get(target_role.lower(), ["Python", "Docker", "SQL", "CI/CD"])
    match_report = match_skills(user_skills, expected)

    base_query = user_query or f"Analyze skills gap for {target_role} position"
    enriched_query = (
        f"{base_query}\n\n"
        f"[Skill Matcher Pre-Check against {target_role} baseline: "
        f"match={match_report['match_percentage']}%, "
        f"matched={match_report['matched_skills']}, "
        f"missing={match_report['missing_skills']}]"
    )

    chain = build_skills_gap_chain()

    response = await chain.ainvoke({
        "user_skills": ", ".join(user_skills) if user_skills else "Not specified",
        "experience_years": experience,
        "target_role": target_role,
        "target_industry": target_industry,
        "query": enriched_query,
    })

    parsed = parse_llm_json(response.content)
    missing = (
        [item.get("skill", "") for item in parsed.get("missing_skills", []) if isinstance(item, dict)]
        if parsed else match_report["missing_skills"]
    )

    return {
        "missing_skills": missing,
        "current_agent": "skills_gap",
        "agent_logs": [
            f"[SkillsGap] Gap analysis complete — target: {target_role} "
            f"(baseline match={match_report['match_percentage']}%)"
        ],
        "messages": [response],
    }
