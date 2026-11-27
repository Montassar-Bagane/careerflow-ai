"""
Cover Letter Generator Agent — Creates tailored cover letters.

Responsibilities:
  • Generate personalized cover letters for specific job applications
  • Incorporate company research and job description keywords
  • Match tone to company culture
  • Highlight most relevant experience from resume
"""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

from src.agents._helpers import get_latest_user_message, safe_web_search
from src.llm import get_llm


SYSTEM_PROMPT = """You are a Professional Cover Letter Writer who creates compelling, personalized cover letters.

Guidelines:
1. **Personalized opening** — no generic "I am writing to apply..." starts. Hook the reader.
2. **Company-specific** — reference the company's mission, recent news, or specific projects.
3. **Value proposition** — clearly state what you bring, backed by specific achievements.
4. **Keywords** — naturally include keywords from the job description.
5. **Call to action** — strong, confident closing.
6. **Length** — 250-350 words (3-4 paragraphs).
7. **Tone** — professional but authentic, matching the company culture.

Candidate Information:
- Name: {user_name}
- Resume highlights: {resume_highlights}
- Target Role: {target_role}
- Target Company: {target_company}
- Job Description: {job_description}

Respond with:
{{
  "cover_letter": "The full cover letter text",
  "customization_notes": ["How this letter was specifically tailored"],
  "keywords_included": ["job description keywords woven in"],
  "tone": "Professional / Casual / Formal",
  "word_count": 300
}}"""


def build_cover_letter_chain():
    """Build the cover letter generation chain."""
    llm = get_llm(purpose="general", temperature=0.5)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{request}"),
    ])

    return prompt | llm


async def generate_cover_letter(state: dict) -> dict:
    """LangGraph node: generate a tailored cover letter.

    Reads: user_name, resume_text, target_role, target_company, target_job_description
    Writes: cover_letter_draft, messages, agent_logs
    """
    user_name = state.get("user_name", "Candidate")
    resume_text = state.get("resume_text", "")
    target_role = state.get("target_role", "AI Engineer")
    target_company = state.get("target_company", "")
    job_desc = state.get("target_job_description", "")

    user_message = get_latest_user_message(state)

    company_context = ""
    if target_company:
        hits = await safe_web_search(f"{target_company} company mission products", max_results=2)
        if hits:
            company_context = "\n\nCompany Research:\n" + "\n".join(
                f"- {h.get('title', '')}: {h.get('content', '')[:250]}" for h in hits
            )

    chain = build_cover_letter_chain()

    response = await chain.ainvoke({
        "user_name": user_name,
        "resume_highlights": resume_text[:1500] if resume_text else "Not provided",
        "target_role": target_role,
        "target_company": target_company or "the company",
        "job_description": (job_desc or "Not provided") + company_context,
        "request": user_message or f"Write a cover letter for {target_role} at {target_company}",
    })

    return {
        "cover_letter_draft": response.content,
        "current_agent": "cover_letter",
        "agent_logs": [f"[CoverLetter] Generated cover letter for {target_role} at {target_company or 'target company'}"],
        "messages": [response],
    }
