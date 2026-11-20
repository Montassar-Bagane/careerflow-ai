# 🚀 CareerFlow AI — Multi-Agent Career Intelligence Platform

> **6 AI agents** orchestrated via **LangGraph** to help job seekers with resume analysis, optimization, job search, interview prep, skills gap analysis, and cover letter generation — all with a **100% free** tech stack.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![LangGraph](https://img.shields.io/badge/LangGraph-0.4+-green?logo=langchain)
![Groq](https://img.shields.io/badge/Groq-Free_Tier-orange)
![Qdrant](https://img.shields.io/badge/Qdrant-Vector_DB-red)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-teal?logo=fastapi)
![Docker](https://img.shields.io/badge/Docker-Compose-blue?logo=docker)

---

## 🏗️ Architecture

```
User Input → [Router Agent] → Intent Classification
                                    │
                ┌───────────────────┼───────────────────┐
                ▼                   ▼                   ▼
        [Resume Analyzer]   [Job Market]   [Interview Coach]
        [Resume Optimizer]  [Skills Gap]   [Cover Letter]
                │                   │                   │
                └───────────────────┼───────────────────┘
                                    ▼
                            [Quality Check]
                                    │
                            ┌───────┴───────┐
                            ▼               ▼
                         [Retry]        [Response]
```

### Tech Stack (100% Free)

| Layer | Technology |
|---|---|
| Agent Orchestration | LangGraph (state machine) |
| LLM (Cloud) | Groq API — Free tier |
| LLM (Local) | Ollama — Llama 3.2 |
| Vector Database | Qdrant (Docker) |
| Observability | LangSmith (5K traces/mo) |
| Embeddings | sentence-transformers (local) |
| Backend | FastAPI + Uvicorn |
| Frontend | Streamlit |
| Deployment | Docker Compose |

---

## ⚡ Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/YOUR_USERNAME/careerflow-ai.git
cd careerflow-ai

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate  # macOS/Linux

# Install dependencies
pip install -e ".[dev]"
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env with your API keys (all free tier):
#   - GROQ_API_KEY    → https://console.groq.com
#   - LANGSMITH_API_KEY → https://smith.langchain.com
#   - TAVILY_API_KEY  → https://tavily.com
```

### 3. Start Qdrant (Vector Database)

```bash
docker compose up qdrant -d
```

### 4. Run the API

```bash
uvicorn src.api.main:app --reload --port 8000
```

### 5. Run the Frontend

```bash
streamlit run frontend/app.py
```

Open **http://localhost:8501** and start chatting with your AI career coach! 🎉

---

## 🤖 The 6 Agents

| Agent | What It Does |
|---|---|
| 📄 **Resume Analyzer** | Parses PDFs/DOCX, scores ATS compatibility (0-100), identifies weaknesses |
| ✍️ **Resume Optimizer** | Rewrites with power verbs, quantified metrics, and ATS keywords |
| 🔍 **Job Market** | Analyzes job market trends, recommends titles, scores compatibility |
| 🎤 **Interview Coach** | Mock interviews with STAR-method feedback and model answers |
| 📊 **Skills Gap** | Identifies missing skills, provides 90-day learning roadmap |
| 📝 **Cover Letter** | Generates tailored cover letters for specific job applications |

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

---

## 📁 Project Structure

```
careerflow-ai/
├── src/
│   ├── agents/          # 6 specialized AI agents
│   ├── graph/           # LangGraph state machine
│   ├── tools/           # PDF parser, ATS scorer, skill matcher
│   ├── memory/          # Qdrant vector store
│   ├── api/             # FastAPI backend
│   ├── config.py        # Settings & env vars
│   └── llm.py           # LLM provider factory
├── frontend/            # Streamlit UI
├── tests/               # Test suite
├── docker-compose.yml   # Qdrant + Redis + API
└── pyproject.toml       # Dependencies
```

---

## 📄 License

MIT License — built as a portfolio project for PFE internship applications.

---

**Built with ❤️ using LangGraph · Groq · Qdrant · FastAPI · Streamlit**
