"""
Resume Analyzer Agent — Parses and scores resumes against ATS standards.

Responsibilities:
  • Extract text from PDF / DOCX uploads
  • Parse into structured sections (contact, education, experience, skills, projects)
  • Score the resume (0–100) on ATS compatibility
  • Return actionable feedback
"""

from __future__ import annotations

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate

from src.llm import get_llm


SYSTEM_PROMPT = """You are an expert Resume Analyst specializing in ATS (Applicant Tracking System) optimization.

Your job is to analyze a resume and provide:
1. **Structured extraction** — parse the resume into sections: contact info, summary, education, work experience, skills, projects, certifications.
2. **ATS Score** (0–100) — evaluate based on:
   - Keyword density and relevance (25 pts)
   - Formatting and structure (20 pts)
   - Quantified achievements with metrics (20 pts)
   - Action verbs usage (15 pts)
   - Section completeness (20 pts)
3. **Feedback** — list of specific, actionable improvements.

Target role context (if provided): {target_role}
Target industry: {target_industry}

Always respond in this JSON format:
{{
  "sections": {{
    "contact": "...",
    "summary": "...",
    "education": ["..."],
    "experience": ["..."],
    "skills": ["..."],
    "projects": ["..."],
    "certifications": ["..."]
  }},
  "ats_score": 72,
  "score_breakdown": {{
    "keywords": 18,
    "formatting": 15,
    "achievements": 12,
    "action_verbs": 12,
    "completeness": 15
  }},
  "feedback": [
    "Add quantified metrics to your experience bullet points (e.g., 'Improved X by 30%')",
    "..."
  ],
  "strengths": ["...", "..."],
  "missing_keywords": ["...", "..."]
}}"""


def build_resume_analyzer_chain():
    """Build the resume analysis chain."""
    llm = get_llm(purpose="general", temperature=0.0)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "Please analyze the following resume:\n\n{resume_text}"),
    ])

    return prompt | llm


async def analyze_resume(state: dict) -> dict:
    """LangGraph node: analyze a resume from state.

    Reads: resume_text, target_role, target_industry
    Writes: resume_structured, resume_score, resume_feedback, agent_logs
    """
    resume_text = state.get("resume_text", "")
    target_role = state.get("target_role", "Software Engineer")
    target_industry = state.get("target_industry", "Technology")

    if not resume_text:
        return {
            "resume_score": 0.0,
            "resume_feedback": ["No resume text provided. Please upload a PDF or DOCX file."],
            "current_agent": "resume_analyzer",
            "agent_logs": ["[ResumeAnalyzer] No resume text found — skipped analysis."],
        }

    chain = build_resume_analyzer_chain()

    response = await chain.ainvoke({
        "resume_text": resume_text,
        "target_role": target_role,
        "target_industry": target_industry,
    })

    # Try to parse the JSON response
    import json
    try:
        result = json.loads(response.content)
        return {
            "resume_structured": result.get("sections", {}),
            "resume_score": float(result.get("ats_score", 0)),
            "resume_feedback": result.get("feedback", []),
            "current_agent": "resume_analyzer",
            "agent_logs": [
                f"[ResumeAnalyzer] Analyzed resume — ATS Score: {result.get('ats_score', 'N/A')}/100"
            ],
            "messages": [response],
        }
    except (json.JSONDecodeError, TypeError):
        # If LLM didn't return valid JSON, still use the raw response
        return {
            "resume_score": 0.0,
            "resume_feedback": [response.content],
            "current_agent": "resume_analyzer",
            "agent_logs": ["[ResumeAnalyzer] Analysis complete (raw response)."],
            "messages": [response],
        }
