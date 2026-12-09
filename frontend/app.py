"""
Streamlit Frontend for CareerFlow AI.

Run with:
    streamlit run frontend/app.py
"""

from __future__ import annotations

import json
import os
import re
import uuid

import httpx
import streamlit as st

# ── Page Config ─────────────────────────────────────────────────
st.set_page_config(
    page_title="CareerFlow AI — Multi-Agent Career Coach",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Constants ───────────────────────────────────────────────────
def _get_api_base() -> str:
    env_val = os.getenv("API_BASE")
    if env_val:
        return env_val
    try:
        return st.secrets.get("API_BASE", "http://localhost:8000/api/v1")
    except Exception:
        return "http://localhost:8000/api/v1"


API_BASE = _get_api_base()


# ── Custom CSS ──────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .hero-card {
        background: linear-gradient(135deg, rgba(37, 99, 235, 0.14), rgba(16, 185, 129, 0.10));
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 14px;
        padding: 1.15rem 1.4rem;
        margin-bottom: 1rem;
    }
    .hero-title {
        font-size: 1.55rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
    }
    .hero-sub {
        font-size: 0.92rem;
        opacity: 0.85;
        margin: 0;
    }
    .pill {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        background: rgba(59, 130, 246, 0.15);
        border: 1px solid rgba(59, 130, 246, 0.35);
        margin-right: 0.35rem;
        margin-bottom: 0.35rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Session State Init ──────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "resume_text" not in st.session_state:
    st.session_state.resume_text = ""
if "last_uploaded_file" not in st.session_state:
    st.session_state.last_uploaded_file = ""
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


# ── Helpers ─────────────────────────────────────────────────────
@st.cache_data(ttl=20, show_spinner=False)
def check_backend_health(api_base: str) -> tuple[bool, str]:
    try:
        r = httpx.get(f"{api_base}/health", timeout=4.0)
        if r.status_code == 200:
            return True, "Online"
        return False, f"HTTP {r.status_code}"
    except Exception:
        return False, "Offline / Waking up"


def format_numbered_text(text: str) -> str:
    """Put inline numbered items like '1) ... 2) ...' onto separate lines and trim trailing fragments."""
    if not text:
        return ""
    cleaned = text.strip()
    # If truncated mid-sentence, trim back to last sentence boundary if one exists
    if cleaned and cleaned[-1] not in ".!?\"')":
        last_dot = max(cleaned.rfind(". "), cleaned.rfind("! "), cleaned.rfind("? "))
        if last_dot > 20:
            cleaned = cleaned[: last_dot + 1]
    return re.sub(r"\s+(?=\d+[.)]\s)", "\n\n", cleaned)


def extract_json(text: str) -> dict | None:
    if not text:
        return None
    cleaned = text.strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)(?:```|$)", cleaned)
    if match:
        cleaned = match.group(1).strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        # Attempt lightweight repair if response was truncated at max_tokens
        if cleaned.startswith("{"):
            for suffix in ("}", '"}', '"]}', '"}]}', '"]}}', '"}]}}'):
                try:
                    parsed = json.loads(cleaned + suffix)
                    return parsed if isinstance(parsed, dict) else None
                except Exception:
                    continue
        return None


def render_structured_response(text: str, agent: str) -> None:
    """Render structured JSON responses cleanly; fall back to markdown."""
    data = extract_json(text)
    if not data:
        st.markdown(text)
        return

    # 1. Resume Analyzer
    if agent == "resume_analyzer" or "ats_score" in data:
        score = int(data.get("ats_score", 0))
        col_a, col_b = st.columns([1, 2])
        with col_a:
            st.metric("ATS Compatibility Score", f"{score}/100")
        with col_b:
            st.write("**Score Progress**")
            st.progress(min(max(score, 0), 100) / 100)

        breakdown = data.get("score_breakdown", {})
        if breakdown:
            cols = st.columns(len(breakdown))
            for col, (k, v) in zip(cols, breakdown.items()):
                col.metric(k.replace("_", " ").title(), v)

        c1, c2 = st.columns(2)
        with c1:
            if data.get("strengths"):
                st.success("**Strengths**")
                for s in data["strengths"]:
                    st.markdown(f"- {s}")
        with c2:
            if data.get("feedback"):
                st.warning("**Actionable Improvements**")
                for f in data["feedback"]:
                    st.markdown(f"- {f}")

        if data.get("missing_keywords"):
            st.write("**Missing Keywords:**")
            pills = "".join(f'<span class="pill">{kw}</span>' for kw in data["missing_keywords"])
            st.markdown(pills, unsafe_allow_html=True)
        return

    # 2. Skills Gap
    if agent == "skills_gap" or "career_readiness_score" in data:
        if "career_readiness_score" in data:
            readiness = int(data["career_readiness_score"])
            st.metric("Career Readiness", f"{readiness}%")
            st.progress(min(max(readiness, 0), 100) / 100)

        if data.get("missing_skills"):
            st.subheader("Missing Skills & Free Resources")
            for item in data["missing_skills"]:
                if isinstance(item, dict):
                    prio = item.get("priority", "medium").upper()
                    with st.expander(f"[{prio}] {item.get('skill', 'Skill')} — {item.get('estimated_learning_time', '')}"):
                        st.write(item.get("reason", ""))
                        for res in item.get("free_resources", []):
                            st.markdown(f"- [{res.get('name', 'Resource')}]({res.get('url', '#')}) ({res.get('type', '')})")
                else:
                    st.markdown(f"- {item}")

        if data.get("90_day_plan"):
            st.subheader("90-Day Roadmap")
            p_cols = st.columns(3)
            for col, (m, desc) in zip(p_cols, data["90_day_plan"].items()):
                col.info(f"**{m.replace('_', ' ').title()}**\n\n{desc}")
        return

    # 3. Job Market
    if agent == "job_market" or "job_matches" in data:
        if data.get("direct_answer"):
            st.markdown(format_numbered_text(data["direct_answer"]))
        if data.get("recommended_titles"):
            st.write("**Recommended Titles:**")
            st.markdown("".join(f'<span class="pill">{t}</span>' for t in data["recommended_titles"]), unsafe_allow_html=True)
        insights = data.get("market_insights", {})
        if insights and insights.get("market_summary"):
            st.info(format_numbered_text(insights.get("market_summary", "")))
        for job in data.get("job_matches", []):
            with st.expander(f"💼 {job.get('title', 'Role')} — Match: {job.get('match_score', 'N/A')}%"):
                if job.get("url"):
                    st.markdown(f"🔗 **Link:** [{job['url']}]({job['url']})")
                st.write(job.get("recommendation", ""))
                st.write("**Matching skills:**", ", ".join(job.get("matching_skills", [])))
                st.write("**Missing:**", ", ".join(job.get("missing_requirements", [])))
        if data.get("strategic_advice"):
            st.success(f"**Strategy:**\n\n{format_numbered_text(data['strategic_advice'])}")
        return

    # 4. Interview Coach
    if agent == "interview_coach" and ("questions" in data or "star_evaluation" in data):
        if "questions" in data:
            for q in data["questions"]:
                with st.expander(f"Q{q.get('id', '')} [{q.get('category', '').title()} · {q.get('difficulty', '')}] {q.get('question', '')}"):
                    st.write("**What interviewers look for:**", q.get("what_they_look_for", ""))
                    st.write("**Model answer outline:**", q.get("model_answer_outline", ""))
            return
        if "star_evaluation" in data:
            st.metric("Answer Score", f"{data.get('score', 0)}/{data.get('max_score', 10)}")
            for k, v in data["star_evaluation"].items():
                st.markdown(f"- **{k.title()}:** {v}")
            if data.get("model_answer"):
                st.info(f"**Polished Model Answer:**\n\n{data['model_answer']}")
            return

    # 5. Resume Optimizer
    if agent == "resume_optimizer" or "optimized_sections" in data:
        sections = data.get("optimized_sections", {})
        if sections.get("summary"):
            st.info(f"**Optimized Summary:**\n\n{sections['summary']}")
        for item in sections.get("experience", []):
            if isinstance(item, dict):
                with st.expander(f"✍️ {item.get('optimized', '')[:80]}..."):
                    st.write("**Original:**", item.get("original", ""))
                    st.success(f"**Optimized:** {item.get('optimized', '')}")
                    if item.get("changes"):
                        st.caption(f"Why: {item['changes']}")
        if sections.get("skills"):
            st.write("**Prioritized Skills:**")
            st.markdown("".join(f'<span class="pill">{s}</span>' for s in sections["skills"]), unsafe_allow_html=True)
        if data.get("keywords_added"):
            st.write("**Keywords Added:**", ", ".join(data["keywords_added"]))
        return

    # 6. Cover Letter
    if agent == "cover_letter" and "cover_letter" in data:
        st.text_area("Generated Cover Letter (ready to copy)", value=data["cover_letter"], height=260)
        if data.get("customization_notes"):
            st.caption("Tailored highlights: " + " · ".join(data["customization_notes"]))
        return

    # Fallback: human-readable sections instead of raw JSON
    for key, value in data.items():
        title = key.replace("_", " ").title()
        if isinstance(value, list):
            st.subheader(title)
            for item in value:
                st.markdown(f"- {item}" if not isinstance(item, dict) else f"- {', '.join(f'**{k}**: {v}' for k, v in item.items())}")
        elif isinstance(value, dict):
            st.subheader(title)
            for k, v in value.items():
                st.markdown(f"- **{k.replace('_', ' ').title()}:** {v}")
        else:
            st.markdown(f"**{title}:** {value}")


def queue_prompt(prompt_text: str) -> None:
    st.session_state.pending_prompt = prompt_text


# ── Sidebar ─────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🚀 CareerFlow AI")
    st.caption("Multi-Agent Career Intelligence")

    is_up, status_label = check_backend_health(API_BASE)
    if is_up:
        st.success(f"API Status: {status_label}")
    else:
        st.warning(f"API Status: {status_label}")
        if st.button("🔄 Retry Connection", use_container_width=True):
            check_backend_health.clear()
            st.rerun()

    st.divider()

    st.subheader("👤 Candidate Profile")
    user_name = st.text_input("Name", value="", placeholder="e.g., Montassar")
    target_role = st.text_input("Target Role", value="AI Engineer", placeholder="e.g., AI Engineer")
    target_industry = st.text_input("Industry", value="Technology", placeholder="e.g., Technology")
    user_skills = st.text_area(
        "Skills (comma-separated)",
        value="",
        placeholder="e.g., Python, LangGraph, FastAPI, Docker, Qdrant",
        height=75,
    )
    experience = st.number_input("Years of Experience", min_value=0, max_value=30, value=0)

    with st.expander("🎯 Target Job / Company (Optional)"):
        target_company = st.text_input("Target Company", value="", placeholder="e.g., Askware, Proxym, Astrolab")
        target_job_description = st.text_area(
            "Job Description / Keywords",
            value="",
            placeholder="Paste job description for keyword matching & cover letter...",
            height=90,
        )

    st.divider()

    st.subheader("📄 Resume Upload")
    uploaded_file = st.file_uploader(
        "Upload PDF, DOCX, or TXT",
        type=["pdf", "docx", "doc", "txt"],
        help="Parsed once and shared across all 6 agents",
    )

    if uploaded_file is not None:
        file_sig = f"{uploaded_file.name}:{uploaded_file.size}"
        if st.session_state.last_uploaded_file != file_sig:
            with st.spinner("📄 Parsing resume..."):
                try:
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type or "application/octet-stream")}
                    response = httpx.post(f"{API_BASE}/upload-resume", files=files, timeout=30)
                    if response.status_code == 200:
                        data = response.json()
                        extracted = (data.get("text") or "").strip()
                        if extracted:
                            st.session_state.resume_text = extracted
                            st.session_state.last_uploaded_file = file_sig
                        else:
                            st.warning("⚠️ No text extracted from this PDF (it may be scanned/image-only). Paste your CV text below instead.")
                    else:
                        st.error(f"❌ Error: {response.json().get('detail', 'Unknown error')}")
                except httpx.ConnectError:
                    st.error("❌ Cannot connect to API backend.")
                except Exception as e:
                    st.error(f"❌ Upload failed: {e}")

    with st.expander("📋 Or Paste Resume Text"):
        pasted_cv = st.text_area(
            "Paste CV text",
            value=st.session_state.resume_text,
            placeholder="Paste your resume text here if PDF extraction is empty...",
            height=120,
            label_visibility="collapsed",
        )
        if pasted_cv.strip() != st.session_state.resume_text:
            st.session_state.resume_text = pasted_cv.strip()

    if st.session_state.resume_text:
        st.success(f"✅ Resume loaded ({len(st.session_state.resume_text):,} chars)")

    st.divider()

    st.subheader("⚡ Quick Actions")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("📊 ATS Score", use_container_width=True):
            queue_prompt("Analyze my resume and give me an ATS score with feedback")
        if st.button("🔍 Find Jobs", use_container_width=True):
            queue_prompt("Search for job opportunities matching my profile")
        if st.button("📈 Skills Gap", use_container_width=True):
            queue_prompt("Analyze what skills I'm missing for my target role")
    with col2:
        if st.button("✍️ Optimize CV", use_container_width=True):
            queue_prompt("Optimize and rewrite my resume for maximum ATS impact")
        if st.button("🎤 Interview", use_container_width=True):
            queue_prompt("Prepare me for a technical interview with practice questions")
        if st.button("📝 Cover Letter", use_container_width=True):
            queue_prompt("Write a cover letter for my target role")

    st.divider()
    if st.button("🗑️ New Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()


# ── Main Area ───────────────────────────────────────────────────
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">💬 CareerFlow AI — Multi-Agent Career Studio</div>
        <p class="hero-sub">
            6 specialized LangGraph agents (ATS Analyzer · CV Optimizer · Job Market · Interview Coach · Skills Gap · Cover Letter)
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Status strip
m1, m2, m3 = st.columns(3)
m1.metric("Target Role", target_role or "Not set")
m2.metric("Resume Status", "Loaded" if st.session_state.resume_text else "Not uploaded")
m3.metric("Messages in Thread", len(st.session_state.messages))

# Empty state starter prompts
if not st.session_state.messages and not st.session_state.pending_prompt:
    st.info("👋 Upload your CV in the sidebar and click any **Quick Action** or pick a starter prompt below:")
    s1, s2, s3 = st.columns(3)
    if s1.button("📊 Score my CV for ATS", use_container_width=True):
        queue_prompt("Analyze my resume and give me an ATS score with feedback")
        st.rerun()
    if s2.button("🎯 PFE Skills Gap Check", use_container_width=True):
        queue_prompt("Analyze what skills I'm missing for my target role")
        st.rerun()
    if s3.button("🎤 5 AI Interview Questions", use_container_width=True):
        queue_prompt("Prepare me for a technical interview with practice questions")
        st.rerun()

# Display chat history
for msg in st.session_state.messages:
    avatar = "👤" if msg["role"] == "user" else "🤖"
    with st.chat_message(msg["role"], avatar=avatar):
        if msg["role"] == "assistant":
            render_structured_response(msg["content"], msg.get("agent", ""))
            if msg.get("agent"):
                st.caption(f"🏷️ Agent: `{msg['agent']}` | Intent: `{msg.get('intent', 'N/A')}`")
            if msg.get("agent_logs"):
                with st.expander("📋 Agent Execution Logs"):
                    for log in msg["agent_logs"]:
                        st.text(log)
        else:
            st.markdown(msg["content"])

# Determine prompt from either chat input or Quick Action button
chat_input_prompt = st.chat_input("Ask about your CV, ATS score, jobs, interviews, or cover letter...")
active_prompt = chat_input_prompt or st.session_state.pending_prompt
if st.session_state.pending_prompt:
    st.session_state.pending_prompt = None

if active_prompt:
    st.session_state.messages.append({"role": "user", "content": active_prompt})
    with st.chat_message("user", avatar="👤"):
        st.markdown(active_prompt)

    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("🧠 Routing to specialized agents..."):
            try:
                payload: dict = {
                    "message": active_prompt,
                    "thread_id": st.session_state.thread_id,
                }
                if user_name:
                    payload["user_name"] = user_name
                if target_role:
                    payload["target_role"] = target_role
                if target_industry:
                    payload["target_industry"] = target_industry
                if user_skills:
                    payload["user_skills"] = [s.strip() for s in user_skills.split(",") if s.strip()]
                if experience > 0:
                    payload["user_experience_years"] = experience
                if target_company:
                    payload["target_company"] = target_company
                if target_job_description:
                    payload["target_job_description"] = target_job_description
                if st.session_state.resume_text:
                    payload["resume_text"] = st.session_state.resume_text

                response = httpx.post(
                    f"{API_BASE}/chat",
                    json=payload,
                    timeout=60.0,
                )

                if response.status_code == 200:
                    data = response.json()
                    agent_name = data.get("agent", "")
                    intent_name = data.get("intent", "N/A")
                    logs = data.get("agent_logs", [])

                    render_structured_response(data["response"], agent_name)
                    st.caption(f"🏷️ Agent: `{agent_name or 'N/A'}` | Intent: `{intent_name}`")

                    if logs:
                        with st.expander("📋 Agent Execution Logs"):
                            for log in logs:
                                st.text(log)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": data["response"],
                        "agent": agent_name,
                        "intent": intent_name,
                        "agent_logs": logs,
                    })
                else:
                    error_detail = response.json().get("detail", "Unknown error")
                    st.error(f"❌ Error ({response.status_code}): {error_detail}")

            except httpx.ReadTimeout:
                st.error(
                    "⏱️ Request timed out after 60s. If you're on Render's free tier, "
                    "the server may have been waking up — click **Retry** or resend your message."
                )
            except httpx.ConnectError:
                st.error(
                    "❌ Cannot connect to the API backend. "
                    "Make sure it's running (`uvicorn src.api.main:app --reload --port 8000`)."
                )
            except Exception as e:
                st.error(f"❌ Error: {e}")

st.divider()
st.caption("CareerFlow AI · LangGraph · Groq · Qdrant · FastAPI · Streamlit")
