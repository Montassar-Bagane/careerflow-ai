"""
Streamlit Frontend for CareerFlow AI.

Run with:
    streamlit run frontend/app.py
"""

import os
import streamlit as st
import httpx

# ── Page Config ─────────────────────────────────────────────────
st.set_page_config(
    page_title="CareerFlow AI",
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


# ── Session State Init ──────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    import uuid
    st.session_state.thread_id = str(uuid.uuid4())
if "resume_text" not in st.session_state:
    st.session_state.resume_text = ""


# ── Sidebar ─────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/rocket.png", width=60)
    st.title("CareerFlow AI")
    st.caption("🤖 Multi-Agent Career Intelligence")

    st.divider()

    st.subheader("👤 Your Profile")
    user_name = st.text_input("Name", value="", placeholder="e.g., Ahmed")
    target_role = st.text_input("Target Role", value="", placeholder="e.g., AI Engineer")
    target_industry = st.text_input("Industry", value="", placeholder="e.g., Technology")
    user_skills = st.text_area(
        "Skills (comma-separated)",
        value="",
        placeholder="e.g., Python, Machine Learning, Docker, FastAPI",
    )
    experience = st.number_input("Years of Experience", min_value=0, max_value=30, value=0)

    st.divider()

    st.subheader("📄 Upload Resume")
    uploaded_file = st.file_uploader(
        "Upload PDF or DOCX",
        type=["pdf", "docx", "doc", "txt"],
        help="Your resume will be parsed and used for analysis",
    )

    if uploaded_file is not None:
        with st.spinner("📄 Parsing resume..."):
            try:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                response = httpx.post(f"{API_BASE}/upload-resume", files=files, timeout=30)
                if response.status_code == 200:
                    data = response.json()
                    st.session_state.resume_text = data["text"]
                    st.success(f"✅ Parsed {data['char_count']:,} characters from {data['filename']}")
                else:
                    st.error(f"❌ Error: {response.json().get('detail', 'Unknown error')}")
            except httpx.ConnectError:
                st.error("❌ Cannot connect to API. Is the backend running?")
            except Exception as e:
                st.error(f"❌ Upload failed: {e}")

    st.divider()

    st.subheader("🎯 Quick Actions")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("📊 Analyze Resume", use_container_width=True):
            st.session_state.messages.append({
                "role": "user",
                "content": "Analyze my resume and give me an ATS score with feedback",
            })
            st.rerun()
        if st.button("🔍 Find Jobs", use_container_width=True):
            st.session_state.messages.append({
                "role": "user",
                "content": "Search for job opportunities matching my profile",
            })
            st.rerun()
        if st.button("📊 Skills Gap", use_container_width=True):
            st.session_state.messages.append({
                "role": "user",
                "content": "Analyze what skills I'm missing for my target role",
            })
            st.rerun()
    with col2:
        if st.button("✍️ Optimize Resume", use_container_width=True):
            st.session_state.messages.append({
                "role": "user",
                "content": "Optimize and rewrite my resume for maximum ATS impact",
            })
            st.rerun()
        if st.button("🎤 Mock Interview", use_container_width=True):
            st.session_state.messages.append({
                "role": "user",
                "content": "Prepare me for a technical interview with practice questions",
            })
            st.rerun()
        if st.button("📝 Cover Letter", use_container_width=True):
            st.session_state.messages.append({
                "role": "user",
                "content": "Write a cover letter for my target role",
            })
            st.rerun()

    st.divider()
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.thread_id = str(__import__("uuid").uuid4())
        st.rerun()


# ── Main Chat Area ──────────────────────────────────────────────
st.header("💬 Chat with CareerFlow AI")
st.caption("Your multi-agent career coach — powered by LangGraph + Groq + Qdrant")

# Display chat history
for msg in st.session_state.messages:
    avatar = "👤" if msg["role"] == "user" else "🤖"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if "agent" in msg and msg["agent"]:
            st.caption(f"🏷️ Agent: `{msg['agent']}` | Intent: `{msg.get('intent', 'N/A')}`")

# Chat input
if prompt := st.chat_input("Ask me anything about your career..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)

    # Send to API
    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("🧠 Agents are working..."):
            try:
                payload = {
                    "message": prompt,
                    "thread_id": st.session_state.thread_id,
                }
                # Add profile context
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

                # Add resume text if available
                if st.session_state.resume_text:
                    payload["resume_text"] = st.session_state.resume_text

                response = httpx.post(
                    f"{API_BASE}/chat",
                    json=payload,
                    timeout=120,
                )

                if response.status_code == 200:
                    data = response.json()
                    st.markdown(data["response"])
                    st.caption(
                        f"🏷️ Agent: `{data.get('agent', 'N/A')}` | "
                        f"Intent: `{data.get('intent', 'N/A')}`"
                    )

                    # Store assistant message
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": data["response"],
                        "agent": data.get("agent", ""),
                        "intent": data.get("intent", ""),
                    })

                    # Show agent logs in expander
                    if data.get("agent_logs"):
                        with st.expander("📋 Agent Execution Logs"):
                            for log in data["agent_logs"]:
                                st.text(log)
                else:
                    error_detail = response.json().get("detail", "Unknown error")
                    st.error(f"❌ Error: {error_detail}")

            except httpx.ConnectError:
                st.error(
                    "❌ Cannot connect to the API backend. "
                    "Make sure it's running:\n\n"
                    "```bash\nuvicorn src.api.main:app --reload --port 8000\n```"
                )
            except Exception as e:
                st.error(f"❌ Error: {e}")


# ── Footer ──────────────────────────────────────────────────────
st.divider()
st.caption(
    "CareerFlow AI — Multi-Agent Career Intelligence Platform | "
    "Built with LangGraph · Groq · Qdrant · FastAPI · Streamlit"
)
