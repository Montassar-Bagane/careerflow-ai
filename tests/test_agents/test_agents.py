"""
Unit tests for agent helpers, upgraded agent nodes, and FastAPI endpoints.
All external LLM / Qdrant / Tavily calls are mocked so tests run offline.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

from src.agents._helpers import get_latest_user_message, parse_llm_json
from src.agents.interview_coach import _load_sample_questions, coach_interview
from src.agents.resume_analyzer import analyze_resume
from src.agents.skills_gap import analyze_skills_gap
from src.api.main import app


class TestAgentHelpers:
    """Test shared agent helper utilities."""

    def test_get_latest_user_message(self):
        state = {
            "messages": [
                HumanMessage(content="first"),
                AIMessage(content="reply"),
                HumanMessage(content="second"),
            ]
        }
        assert get_latest_user_message(state) == "second"

    def test_parse_llm_json_with_fences(self):
        raw = '```json\n{"ats_score": 88, "feedback": ["Great"]}\n```'
        parsed = parse_llm_json(raw)
        assert parsed == {"ats_score": 88, "feedback": ["Great"]}

    def test_parse_llm_json_invalid_returns_none(self):
        assert parse_llm_json("not json at all") is None


class TestAgentsWithMocks:
    """Test agent nodes with mocked LLM chains."""

    async def test_resume_analyzer_with_text(self):
        fake_chain = MagicMock()
        fake_chain.ainvoke = AsyncMock(
            return_value=AIMessage(
                content='{"sections": {"skills": ["Python"]}, "ats_score": 82, "feedback": ["Good"]}'
            )
        )
        with (
            patch("src.agents.resume_analyzer.build_resume_analyzer_chain", return_value=fake_chain),
            patch("src.agents.resume_analyzer.safe_qdrant_upsert", return_value=0),
        ):
            res = await analyze_resume({
                "resume_text": "John Doe\nSkills: Python, Docker\nExperience: Built APIs improving speed by 30%",
                "target_role": "AI Engineer",
            })

        assert res["current_agent"] == "resume_analyzer"
        assert res["resume_score"] == 82.0
        assert res["resume_feedback"] == ["Good"]

    async def test_skills_gap_populates_missing_skills(self):
        fake_chain = MagicMock()
        fake_chain.ainvoke = AsyncMock(
            return_value=AIMessage(
                content='{"missing_skills": [{"skill": "LangGraph"}, {"skill": "Docker"}]}'
            )
        )
        with patch("src.agents.skills_gap.build_skills_gap_chain", return_value=fake_chain):
            res = await analyze_skills_gap({
                "user_skills": ["Python"],
                "target_role": "AI Engineer",
                "messages": [HumanMessage(content="What skills am I missing?")],
            })

        assert res["current_agent"] == "skills_gap"
        assert res["missing_skills"] == ["LangGraph", "Docker"]

    async def test_interview_coach_loads_sample_questions(self):
        qs = _load_sample_questions("technical")
        assert len(qs) >= 1

        fake_chain = MagicMock()
        fake_chain.ainvoke = AsyncMock(return_value=AIMessage(content='{"questions": []}'))
        with (
            patch("src.agents.interview_coach.build_interview_coach_chain", return_value=fake_chain),
            patch("src.agents.interview_coach.safe_qdrant_search", return_value=[]),
        ):
            res = await coach_interview({
                "target_role": "AI Engineer",
                "user_skills": ["Python"],
                "messages": [HumanMessage(content="Give me technical interview questions")],
            })

        assert res["current_agent"] == "interview_coach"
        assert len(res["interview_questions"]) >= 1


class TestAPIEndpoints:
    """Test FastAPI endpoints without external services."""

    def test_health_endpoint(self):
        client = TestClient(app)
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert len(data["agents"]) == 6

    def test_upload_resume_txt(self):
        client = TestClient(app)
        resp = client.post(
            "/api/v1/upload-resume",
            files={"file": ("cv.txt", b"Ahmed\nPython, LangGraph, FastAPI", "text/plain")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["filename"] == "cv.txt"
        assert "LangGraph" in data["text"]
