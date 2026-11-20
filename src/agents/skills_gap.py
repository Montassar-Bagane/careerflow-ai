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

from src.llm import get_llm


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

    # Get user query
    messages = state.get("messages", [])
    user_query = ""
    for msg in reversed(messages):
        if hasattr(msg, "type") and msg.type == "human":
            user_query = msg.content
            break

    chain = build_skills_gap_chain()

    response = await chain.ainvoke({
        "user_skills": ", ".join(user_skills) if user_skills else "Not specified",
        "experience_years": experience,
        "target_role": target_role,
        "target_industry": target_industry,
        "query": user_query or f"Analyze skills gap for {target_role} position",
    })

    return {
        "current_agent": "skills_gap",
        "agent_logs": [f"[SkillsGap] Gap analysis complete — target: {target_role}"],
        "messages": [response],
    }
