"""Quick manual live check against a running local FastAPI server."""

import json
import httpx


def main():
    r = httpx.get("http://127.0.0.1:8000/api/v1/health", timeout=10)
    print("=== HEALTH CHECK ===")
    print(json.dumps(r.json(), indent=2))

    print("\n=== CHAT TEST ===")
    r = httpx.post(
        "http://127.0.0.1:8000/api/v1/chat",
        json={
            "message": "Hello! I am an AI engineering student from Tunisia looking for a PFE internship. What can you help me with?",
            "thread_id": "test-1",
            "user_name": "Ahmed",
            "target_role": "AI Engineer",
            "target_industry": "Technology",
            "user_skills": ["Python", "Machine Learning", "LangGraph", "Docker", "FastAPI"],
            "user_experience_years": 0,
        },
        timeout=120,
    )
    print("Status:", r.status_code)
    print(json.dumps(r.json(), indent=2, ensure_ascii=False)[:2000])


if __name__ == "__main__":
    main()
