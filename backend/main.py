"""FastAPI backend — chat, sections, feedback endpoints."""

import json
import uuid

import mlflow
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from agent import run_agent
from config import settings

app = FastAPI(title="BMO MDA Insights API")

# In-memory session store (would be Redis in production)
sessions: dict[str, list[dict]] = {}


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    session_id: str | None = None
    message: str
    section_filter: str | None = None


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    citations: list[dict]
    trace_id: str | None


class FeedbackRequest(BaseModel):
    trace_id: str
    rating: str  # "positive" or "negative"


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/sections")
def get_sections():
    """Return available document sections for the sidebar filter."""
    try:
        with open(settings.manifest_path) as f:
            manifest = json.load(f)
        return {"sections": manifest.get("sections", [])}
    except FileNotFoundError:
        return {"sections": []}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """Run the agent on a user message and return the response."""
    # Get or create session
    session_id = req.session_id or str(uuid.uuid4())
    if session_id not in sessions:
        sessions[session_id] = []

    history = sessions[session_id]

    try:
        result = await run_agent(
            message=req.message,
            conversation_history=history,
            section_filter=req.section_filter,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent error: {str(e)}")

    # Update session history
    history.append({"role": "user", "content": req.message})
    history.append({"role": "assistant", "content": result["answer"]})

    return ChatResponse(
        session_id=session_id,
        answer=result["answer"],
        citations=result["citations"],
        trace_id=result.get("trace_id"),
    )


@app.post("/feedback")
def submit_feedback(req: FeedbackRequest):
    """Log user feedback (thumbs up/down) to MLflow."""
    try:
        mlflow.log_param(f"feedback_{req.trace_id}", req.rating)
    except Exception:
        pass

    # Also log as a metric for easier querying
    try:
        score = 1.0 if req.rating == "positive" else 0.0
        with mlflow.start_run(run_name=f"feedback_{req.trace_id}"):
            mlflow.log_metric("user_feedback", score)
            mlflow.set_tag("trace_id", req.trace_id)
            mlflow.set_tag("feedback_rating", req.rating)
    except Exception:
        pass

    return {"status": "logged", "trace_id": req.trace_id, "rating": req.rating}


@app.get("/sessions/{session_id}/history")
def get_session_history(session_id: str):
    """Return conversation history for a session."""
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"session_id": session_id, "messages": sessions[session_id]}
