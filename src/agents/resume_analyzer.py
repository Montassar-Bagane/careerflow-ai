"""
Resume Analyzer Agent — Parses and scores resumes against ATS standards.

Responsibilities:
  • Extract text from PDF / DOCX uploads
  • Parse into structured sections (contact, education, experience, skills, projects)
  • Score the resume (0–100) on ATS compatibility
  • Return actionable feedback
"""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

from src.agents._helpers import parse_llm_json, safe_qdrant_upsert_async
from src.llm import get_llm
from src.tools.ats_scorer import score_resume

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

    # Deterministic ATS baseline + optional vector indexing
    job_desc = state.get("target_job_description", "")
    job_keywords = [w.strip(",.") for w in job_desc.split() if len(w) > 3][:15] if job_desc else None
    ats_report = score_resume(resume_text, job_keywords=job_keywords)
    indexed_count = await safe_qdrant_upsert_async(
        documents=[resume_text[:4000]],
        metadatas=[{"target_role": target_role, "ats_baseline": ats_report.total_score}],
        namespace="resumes",
    )

    chain = build_resume_analyzer_chain()

    response = await chain.ainvoke({
        "resume_text": (
            f"{resume_text}\n\n"
            f"[Deterministic ATS Pre-Check: {ats_report.total_score}/100 | "
            f"Issues: {ats_report.issues} | Suggestions: {ats_report.suggestions}]"
        ),
        "target_role": target_role,
        "target_industry": target_industry,
    })

    result = parse_llm_json(response.content)
    logs = [f"[ResumeAnalyzer] Deterministic ATS baseline: {ats_report.total_score}/100"]
    if indexed_count:
        logs.append("[ResumeAnalyzer] Indexed resume into Qdrant (namespace='resumes').")

    if result:
        llm_score = float(result.get("ats_score", ats_report.total_score))
        logs.append(f"[ResumeAnalyzer] Analyzed resume — ATS Score: {llm_score}/100")
        return {
            "resume_structured": result.get("sections", {}),
            "resume_score": llm_score,
            "resume_feedback": result.get("feedback", ats_report.suggestions),
            "current_agent": "resume_analyzer",
            "agent_logs": logs,
            "messages": [response],
        }

    logs.append("[ResumeAnalyzer] Analysis complete (raw response).")
    return {
        "resume_score": ats_report.total_score,
        "resume_feedback": [response.content],
        "current_agent": "resume_analyzer",
        "agent_logs": logs,
        "messages": [response],
    }
