"""
ATS (Applicant Tracking System) scorer — rule-based resume scoring.

Provides a fast, deterministic score without needing an LLM call.
Used as a pre-check before sending to the Resume Analyzer agent.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class ATSReport:
    """ATS scoring report."""

    total_score: float = 0.0
    keyword_score: float = 0.0
    formatting_score: float = 0.0
    achievement_score: float = 0.0
    action_verb_score: float = 0.0
    completeness_score: float = 0.0
    issues: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)


# Common ATS action verbs
ACTION_VERBS = {
    "achieved", "architected", "automated", "built", "collaborated",
    "created", "delivered", "designed", "developed", "drove",
    "engineered", "established", "executed", "generated", "implemented",
    "improved", "increased", "integrated", "launched", "led",
    "managed", "optimized", "orchestrated", "pioneered", "reduced",
    "refactored", "scaled", "shipped", "spearheaded", "streamlined",
    "transformed", "accelerated", "analyzed", "configured", "deployed",
    "maintained", "mentored", "migrated", "monitored", "resolved",
}

# Required resume sections
EXPECTED_SECTIONS = {
    "education": ["education", "academic", "university", "degree", "bachelor", "master", "engineer"],
    "experience": ["experience", "work", "internship", "employment", "professional"],
    "skills": ["skills", "technologies", "tech stack", "competencies", "tools"],
    "contact": ["email", "phone", "linkedin", "github", "@"],
    "projects": ["project", "portfolio", "personal project"],
}


def score_resume(text: str, job_keywords: list[str] | None = None) -> ATSReport:
    """Score a resume text against ATS criteria.

    Args:
        text: Raw resume text.
        job_keywords: Optional list of target job keywords.

    Returns:
        ATSReport with scores and suggestions.
    """
    report = ATSReport()
    text_lower = text.lower()
    words = text_lower.split()

    # ── 1. Keyword Score (25 pts) ───────────────────────────────
    if job_keywords:
        found = sum(1 for kw in job_keywords if kw.lower() in text_lower)
        report.keyword_score = min(25, (found / max(len(job_keywords), 1)) * 25)
        missing = [kw for kw in job_keywords if kw.lower() not in text_lower]
        if missing:
            report.suggestions.append(
                f"Add these keywords: {', '.join(missing[:5])}"
            )
    else:
        # No job keywords provided — give a base score
        report.keyword_score = 15
        report.suggestions.append("Provide a target job description for keyword analysis.")

    # ── 2. Formatting Score (20 pts) ────────────────────────────
    format_score = 20
    if len(text) < 200:
        format_score -= 10
        report.issues.append("Resume is too short (< 200 chars).")
    if len(text) > 5000:
        format_score -= 5
        report.issues.append("Resume might be too long for ATS (> 5000 chars).")
    if "\t" in text:
        format_score -= 3
        report.issues.append("Contains tabs — some ATS systems misread them.")

    report.formatting_score = max(0, format_score)

    # ── 3. Achievement Score (20 pts) ───────────────────────────
    # Look for quantified achievements (numbers, percentages)
    metrics = re.findall(r'\d+[%+]|\d+\s*(?:users|clients|customers|projects|months|years)', text_lower)
    metric_count = len(metrics)

    if metric_count >= 5:
        report.achievement_score = 20
    elif metric_count >= 3:
        report.achievement_score = 15
    elif metric_count >= 1:
        report.achievement_score = 10
    else:
        report.achievement_score = 5
        report.suggestions.append(
            "Add quantified achievements (e.g., 'Improved load time by 40%')."
        )

    # ── 4. Action Verb Score (15 pts) ───────────────────────────
    found_verbs = ACTION_VERBS.intersection(set(words))

    if len(found_verbs) >= 8:
        report.action_verb_score = 15
    elif len(found_verbs) >= 5:
        report.action_verb_score = 12
    elif len(found_verbs) >= 2:
        report.action_verb_score = 8
    else:
        report.action_verb_score = 3
        report.suggestions.append(
            "Start bullet points with action verbs: Developed, Architected, Optimized, etc."
        )

    # ── 5. Completeness Score (20 pts) ──────────────────────────
    sections_found = 0
    for section_name, markers in EXPECTED_SECTIONS.items():
        if any(marker in text_lower for marker in markers):
            sections_found += 1
        else:
            report.issues.append(f"Missing section: {section_name}")

    report.completeness_score = (sections_found / len(EXPECTED_SECTIONS)) * 20

    # ── Total ───────────────────────────────────────────────────
    report.total_score = round(
        report.keyword_score
        + report.formatting_score
        + report.achievement_score
        + report.action_verb_score
        + report.completeness_score,
        1,
    )

    return report
