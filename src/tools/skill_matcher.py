"""
Skill matcher — compares candidate skills against job requirements.

Uses fuzzy matching and synonym mapping to handle variations like
"JS" ↔ "JavaScript", "ML" ↔ "Machine Learning", etc.
"""

from __future__ import annotations


# ── Skill Synonyms ──────────────────────────────────────────────
SKILL_SYNONYMS: dict[str, set[str]] = {
    "python": {"python", "python3", "py"},
    "javascript": {"javascript", "js", "ecmascript"},
    "typescript": {"typescript", "ts"},
    "react": {"react", "reactjs", "react.js"},
    "node.js": {"node.js", "nodejs", "node"},
    "machine learning": {"machine learning", "ml", "machine-learning"},
    "deep learning": {"deep learning", "dl", "deep-learning"},
    "natural language processing": {"nlp", "natural language processing", "nlu"},
    "computer vision": {"computer vision", "cv", "image recognition"},
    "docker": {"docker", "containerization", "containers"},
    "kubernetes": {"kubernetes", "k8s"},
    "aws": {"aws", "amazon web services"},
    "gcp": {"gcp", "google cloud", "google cloud platform"},
    "azure": {"azure", "microsoft azure"},
    "sql": {"sql", "mysql", "postgresql", "postgres", "sqlite"},
    "nosql": {"nosql", "mongodb", "cassandra", "dynamodb"},
    "ci/cd": {"ci/cd", "cicd", "continuous integration", "continuous deployment", "github actions", "jenkins"},
    "tensorflow": {"tensorflow", "tf"},
    "pytorch": {"pytorch", "torch"},
    "fastapi": {"fastapi", "fast api"},
    "langchain": {"langchain", "lang chain"},
    "langgraph": {"langgraph", "lang graph"},
}


def normalize_skill(skill: str) -> str:
    """Normalize a skill name to its canonical form."""
    skill_lower = skill.strip().lower()

    for canonical, synonyms in SKILL_SYNONYMS.items():
        if skill_lower in synonyms:
            return canonical

    return skill_lower


def match_skills(
    candidate_skills: list[str],
    required_skills: list[str],
) -> dict:
    """Match candidate skills against job requirements.

    Returns:
        Dict with matched, missing, and extra skills + match percentage.
    """
    # Normalize everything
    candidate_normalized = {normalize_skill(s) for s in candidate_skills}
    required_normalized = {normalize_skill(s) for s in required_skills}

    matched = candidate_normalized & required_normalized
    missing = required_normalized - candidate_normalized
    extra = candidate_normalized - required_normalized

    total_required = len(required_normalized)
    match_pct = (len(matched) / total_required * 100) if total_required > 0 else 0

    return {
        "match_percentage": round(match_pct, 1),
        "matched_skills": sorted(matched),
        "missing_skills": sorted(missing),
        "extra_skills": sorted(extra),
        "total_required": total_required,
        "total_matched": len(matched),
    }
