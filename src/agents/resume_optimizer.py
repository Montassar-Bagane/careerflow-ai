"""
Resume Optimizer Agent — Rewrites resume sections for maximum ATS impact.

Responsibilities:
  • Rewrite bullet points with strong action verbs and quantified metrics
  • Inject relevant keywords from the target job description
  • Provide before/after comparisons
  • Maintain authenticity — enhance, don't fabricate
"""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

from src.llm import get_llm


SYSTEM_PROMPT = """You are an expert Resume Writer and ATS Optimization Specialist.

Your task is to take a resume (or specific sections) and rewrite them to maximize ATS compatibility and recruiter appeal.

Rules:
1. **Power verbs** — Start every bullet with a strong action verb (Architected, Spearheaded, Optimized, Engineered, Automated, Accelerated, etc.)
2. **Quantify everything** — Add metrics, percentages, counts. If not available, use realistic estimates with "~" prefix.
3. **Keywords** — Naturally weave in keywords from the target job description.
4. **Concise** — Each bullet should be 1-2 lines max.
5. **Authentic** — Enhance presentation, NEVER fabricate experience.
6. **ATS-friendly** — Use standard section headers, avoid tables/columns/graphics.

Target role: {target_role}
Target job description keywords: {keywords}

Respond with:
{{
  "optimized_sections": {{
    "summary": "Rewritten professional summary",
    "experience": [
      {{
        "original": "Original bullet point",
        "optimized": "Rewritten bullet point",
        "changes": "What was improved"
      }}
    ],
    "skills": ["Reorganized skill list prioritized by relevance"]
  }},
  "keywords_added": ["list of keywords woven in"],
  "estimated_score_boost": "+15 points"
}}"""


def build_resume_optimizer_chain():
    """Build the resume optimization chain."""
    llm = get_llm(purpose="general", temperature=0.3)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", (
            "Here is the resume to optimize:\n\n{resume_text}\n\n"
            "Previous analysis feedback:\n{feedback}\n\n"
            "Please rewrite and optimize it."
        )),
    ])

    return prompt | llm


async def optimize_resume(state: dict) -> dict:
    """LangGraph node: optimize a resume based on analysis feedback.

    Reads: resume_text, resume_feedback, target_role, target_job_description
    Writes: messages, agent_logs
    """
    resume_text = state.get("resume_text", "")
    feedback = state.get("resume_feedback", [])
    target_role = state.get("target_role", "Software Engineer")
    job_desc = state.get("target_job_description", "")

    # Extract keywords from job description
    keywords = job_desc if job_desc else "Python, Machine Learning, AI, Data Science"

    chain = build_resume_optimizer_chain()

    response = await chain.ainvoke({
        "resume_text": resume_text,
        "target_role": target_role,
        "keywords": keywords,
        "feedback": "\n".join(feedback) if feedback else "No prior feedback.",
    })

    return {
        "current_agent": "resume_optimizer",
        "agent_logs": ["[ResumeOptimizer] Resume sections rewritten with ATS optimization."],
        "messages": [response],
    }
