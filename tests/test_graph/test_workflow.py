"""
Tests for the LangGraph workflow — verifies graph structure and routing.
"""

from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, patch

from src.graph.state import CareerFlowState
from src.graph.edges import route_by_intent, should_retry
from src.tools.ats_scorer import score_resume
from src.tools.skill_matcher import match_skills, normalize_skill


# ── Test Routing Logic ──────────────────────────────────────────

class TestRouteByIntent:
    """Test the conditional edge routing function."""

    def test_routes_resume_analyze(self):
        state = {"intent": "resume_analyze"}
        assert route_by_intent(state) == "resume_analyzer"

    def test_routes_resume_optimize(self):
        state = {"intent": "resume_optimize"}
        assert route_by_intent(state) == "resume_optimizer"

    def test_routes_job_search(self):
        state = {"intent": "job_search"}
        assert route_by_intent(state) == "job_market"

    def test_routes_interview_prep(self):
        state = {"intent": "interview_prep"}
        assert route_by_intent(state) == "interview_coach"

    def test_routes_skills_gap(self):
        state = {"intent": "skills_gap"}
        assert route_by_intent(state) == "skills_gap"

    def test_routes_cover_letter(self):
        state = {"intent": "cover_letter"}
        assert route_by_intent(state) == "cover_letter"

    def test_routes_general_chat(self):
        state = {"intent": "general_chat"}
        assert route_by_intent(state) == "general_chat"

    def test_routes_unknown_to_general(self):
        state = {"intent": "unknown_stuff"}
        assert route_by_intent(state) == "general_chat"

    def test_routes_empty_intent(self):
        state = {}
        assert route_by_intent(state) == "general_chat"


class TestShouldRetry:
    """Test the quality-check retry logic."""

    def test_retry_on_error_under_limit(self):
        state = {"error": "Response too short", "retry_count": 0}
        assert should_retry(state) == "retry"

    def test_retry_on_error_at_limit(self):
        state = {"error": "Response too short", "retry_count": 1}
        assert should_retry(state) == "retry"

    def test_no_retry_at_max(self):
        state = {"error": "Still bad", "retry_count": 2}
        assert should_retry(state) == "finish"

    def test_finish_on_success(self):
        state = {"error": None, "retry_count": 0}
        assert should_retry(state) == "finish"


# ── Test ATS Scorer ─────────────────────────────────────────────

class TestATSScorer:
    """Test the rule-based ATS scorer."""

    def test_scores_a_decent_resume(self):
        resume = """
        John Doe
        email: john@example.com | linkedin.com/in/john | github.com/john

        EDUCATION
        BSc Computer Science, University of Tunis, 2024

        EXPERIENCE
        Software Engineer Intern, Tech Corp (2023-2024)
        - Developed a REST API serving 500+ users daily
        - Optimized database queries reducing load time by 40%
        - Implemented CI/CD pipeline with GitHub Actions

        SKILLS
        Python, JavaScript, Docker, PostgreSQL, FastAPI, React

        PROJECTS
        CareerFlow AI — Multi-agent career coaching platform
        - Architected a LangGraph-based system with 6 specialized agents
        - Built RAG pipeline with Qdrant achieving 90% retrieval accuracy
        """
        report = score_resume(resume)
        assert report.total_score > 50
        assert report.completeness_score > 10

    def test_scores_empty_resume_low(self):
        report = score_resume("hello")
        assert report.total_score < 40

    def test_detects_missing_sections(self):
        report = score_resume("Just some random text without any sections")
        assert len(report.issues) > 0

    def test_keyword_matching(self):
        resume = "Python developer with Machine Learning experience"
        report = score_resume(resume, job_keywords=["python", "machine learning", "docker"])
        assert report.keyword_score > 0


# ── Test Skill Matcher ──────────────────────────────────────────

class TestSkillMatcher:
    """Test the skill matching and normalization."""

    def test_normalize_synonyms(self):
        assert normalize_skill("JS") == "javascript"
        assert normalize_skill("ML") == "machine learning"
        assert normalize_skill("k8s") == "kubernetes"
        assert normalize_skill("TF") == "tensorflow"

    def test_normalize_unknown(self):
        assert normalize_skill("SomeNewTech") == "somenewtool" or normalize_skill("SomeNewTech") == "somenewtech"

    def test_match_skills_full_overlap(self):
        result = match_skills(
            candidate_skills=["Python", "Docker", "FastAPI"],
            required_skills=["python", "docker", "fastapi"],
        )
        assert result["match_percentage"] == 100.0
        assert len(result["missing_skills"]) == 0

    def test_match_skills_partial(self):
        result = match_skills(
            candidate_skills=["Python", "Docker"],
            required_skills=["Python", "Docker", "Kubernetes", "AWS"],
        )
        assert result["match_percentage"] == 50.0
        assert "kubernetes" in result["missing_skills"]
        assert "aws" in result["missing_skills"]

    def test_match_with_synonyms(self):
        result = match_skills(
            candidate_skills=["JS", "k8s"],
            required_skills=["JavaScript", "Kubernetes"],
        )
        assert result["match_percentage"] == 100.0

    def test_match_empty_required(self):
        result = match_skills(
            candidate_skills=["Python"],
            required_skills=[],
        )
        assert result["match_percentage"] == 0


# ── Test Graph Compilation ──────────────────────────────────────

class TestGraphCompilation:
    """Test that the graph compiles without errors."""

    def test_graph_builds(self):
        from src.graph.workflow import build_graph
        graph = build_graph()
        assert graph is not None

    def test_graph_has_expected_nodes(self):
        from src.graph.workflow import build_graph
        graph = build_graph()
        # The compiled graph should have nodes
        node_names = set(graph.get_graph().nodes.keys())
        expected = {
            "router", "resume_analyzer", "resume_optimizer",
            "job_market", "interview_coach", "skills_gap",
            "cover_letter", "general_chat", "quality_check",
        }
        assert expected.issubset(node_names), f"Missing nodes: {expected - node_names}"
