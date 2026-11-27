"""
FastAPI route handlers for CareerFlow AI.
"""

from __future__ import annotations

from fastapi import APIRouter, UploadFile, File, HTTPException
from langchain_core.messages import HumanMessage, AIMessage

from src.api.schemas import ChatRequest, ChatResponse, ResumeUploadResponse, HealthResponse
from src.graph.workflow import build_graph
from src.tools.pdf_parser import extract_text_from_bytes


router = APIRouter()

# Build the graph once at module level (with in-memory checkpointer)
_graph = build_graph()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse()


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Send a message to the multi-agent system.

    The router classifies intent and dispatches to the right agent.
    Thread ID enables multi-turn conversations with memory.
    """
    # Build the input state
    input_state: dict = {
        "messages": [HumanMessage(content=request.message)],
    }

    # Add optional context from the request
    if request.user_name:
        input_state["user_name"] = request.user_name
    if request.target_role:
        input_state["target_role"] = request.target_role
    if request.target_industry:
        input_state["target_industry"] = request.target_industry
    if request.user_skills:
        input_state["user_skills"] = request.user_skills
    if request.user_experience_years is not None:
        input_state["user_experience_years"] = request.user_experience_years
    if request.target_company:
        input_state["target_company"] = request.target_company
    if request.target_job_description:
        input_state["target_job_description"] = request.target_job_description
    if request.resume_text:
        input_state["resume_text"] = request.resume_text

    # Config with thread_id for conversation persistence
    config = {"configurable": {"thread_id": request.thread_id}}

    try:
        result = await _graph.ainvoke(input_state, config=config)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent error: {str(e)}")

    # Extract the last AI message as the response
    response_text = ""
    messages = result.get("messages", [])
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            response_text = msg.content
            break

    return ChatResponse(
        response=response_text or "I couldn't generate a response. Please try again.",
        intent=result.get("intent", "general_chat"),
        agent=result.get("current_agent", ""),
        agent_logs=result.get("agent_logs", []),
        thread_id=request.thread_id,
    )


@router.post("/upload-resume", response_model=ResumeUploadResponse)
async def upload_resume(file: UploadFile = File(...)):
    """Upload a resume (PDF or DOCX) and extract its text.

    The extracted text can then be passed in the `resume_text` field
    of subsequent /chat requests, or used directly with the
    resume_analyze / resume_optimize intents.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided.")

    allowed_extensions = {".pdf", ".docx", ".doc", ".txt"}
    ext = "." + file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {ext}. Allowed: {allowed_extensions}",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file.")

    try:
        text = extract_text_from_bytes(content, file.filename)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Failed to parse file: {str(e)}")

    return ResumeUploadResponse(
        text=text,
        char_count=len(text),
        filename=file.filename,
    )
