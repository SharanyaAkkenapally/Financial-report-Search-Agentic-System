"""OpenAI Agents SDK agent definition with MLflow tracing."""

import json
import os

import mlflow
from agents import Agent, Runner, function_tool

from config import settings
from prompts import build_system_prompt
from tools import search_documents

# Enable MLflow auto-tracing for OpenAI calls (non-fatal if MLflow is unreachable)
try:
    mlflow.openai.autolog()
except Exception:
    pass


def _load_sections() -> list[str]:
    """Load section names from the manifest file."""
    try:
        with open(settings.manifest_path) as f:
            manifest = json.load(f)
        return manifest.get("sections", [])
    except FileNotFoundError:
        return []


# Wrap search_documents as an agent tool
@function_tool
def search_documents_tool(query: str, section_filter: str | None = None) -> str:
    """Search the BMO 2025 Annual Report MDA section for relevant pages.

    Use this tool when the user asks about BMO-specific information such as
    financial performance, strategy, risk management, capital adequacy, or
    any topic covered in the Management's Discussion and Analysis.

    Args:
        query: A specific search query describing what information to find.
        section_filter: Optional section name to restrict search to a specific part of the document.

    Returns:
        JSON with the top matching pages including page numbers, section headings,
        content types, text previews, and relevance scores.
    """
    return search_documents(query, section_filter)


def create_agent() -> Agent:
    """Create and return the BMO analyst agent."""
    sections = _load_sections()
    system_prompt = build_system_prompt(sections)

    agent = Agent(
        name="bmo-analyst",
        model="gpt-4o",
        instructions=system_prompt,
        tools=[search_documents_tool],
    )
    return agent


async def run_agent(
    message: str,
    conversation_history: list[dict] | None = None,
    section_filter: str | None = None,
) -> dict:
    """Run the agent with a user message and return the response.

    Args:
        message: The user's question.
        conversation_history: Previous messages in the conversation.
        section_filter: Optional section filter to hint in the message.

    Returns:
        dict with 'answer', 'citations', and 'trace_id'.
    """
    agent = create_agent()

    # Build input messages
    input_messages = []
    if conversation_history:
        for msg in conversation_history:
            input_messages.append({
                "role": msg["role"],
                "content": msg["content"],
            })

    # If section filter is set, prepend hint to the user message
    user_content = message
    if section_filter:
        user_content = f"[Focus on section: {section_filter}] {message}"

    input_messages.append({"role": "user", "content": user_content})

    # Run the agent
    trace_id = None
    try:
        with mlflow.start_span(name="agent_run") as span:
            trace_id = getattr(span, "request_id", None)
            result = await Runner.run(agent, input_messages)
    except Exception:
        # MLflow tracing failed — run agent without tracing
        result = await Runner.run(agent, input_messages)

    citations = _extract_citations(result)
    return {
        "answer": result.final_output,
        "citations": citations,
        "trace_id": trace_id,
    }


def _extract_citations(result) -> list[dict]:
    """Extract citation information from agent tool call outputs."""
    citations = []
    for item in result.new_items:
        # ToolCallOutputItem contains the tool's return value
        if hasattr(item, "output") and isinstance(item.output, str):
            try:
                pages = json.loads(item.output)
                if isinstance(pages, list):
                    for page in pages:
                        citations.append({
                            "page_num": page.get("page_num"),
                            "heading": page.get("heading", ""),
                            "relevance_score": page.get("relevance_score", 0),
                            "text_preview": page.get("text_preview", ""),
                        })
            except (json.JSONDecodeError, TypeError):
                pass
    return citations
