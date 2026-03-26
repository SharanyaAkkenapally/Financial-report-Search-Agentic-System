"""Search tool for the agent — embeds query via OpenAI, searches Qdrant, reranks results."""

import json
import math

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue
from sentence_transformers import CrossEncoder
from tenacity import retry, stop_after_attempt, wait_exponential

from config import settings

# Load reranker once at module level (downloaded on first use, ~90MB)
_reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")


def _get_openai_client() -> OpenAI:
    return OpenAI(api_key=settings.openai_api_key)


def _get_qdrant_client() -> QdrantClient:
    return QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
def _embed_query(query: str) -> list[float]:
    """Embed a text query using OpenAI text-embedding-3-small."""
    client = _get_openai_client()
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=query,
    )
    return response.data[0].embedding


def search_documents(query: str, section_filter: str | None = None) -> str:
    """Search the BMO MDA document for relevant chunks.

    Args:
        query: The search query describing what information to find.
        section_filter: Optional section/heading name to restrict search to.

    Returns:
        JSON string with the top matching document chunks and their metadata.
    """
    # Embed the query
    query_vector = _embed_query(query)

    # Build optional filter
    qdrant_filter = None
    if section_filter:
        qdrant_filter = Filter(
            must=[
                FieldCondition(
                    key="section_heading",
                    match=MatchValue(value=section_filter),
                )
            ]
        )

    # Fetch top 20 candidates from Qdrant
    qdrant = _get_qdrant_client()
    response = qdrant.query_points(
        collection_name=settings.collection_name,
        query=query_vector,
        query_filter=qdrant_filter,
        limit=20,
        with_payload=True,
    )
    candidates = response.points

    if not candidates:
        return json.dumps([])

    # Rerank using cross-encoder
    payloads = [hit.payload for hit in candidates]
    texts = [p.get("chunk_text", "") for p in payloads]
    pairs = [[query, text] for text in texts]
    rerank_scores = _reranker.predict(pairs)

    # Boost chart/diagram chunks when query is about visuals
    _VISUAL_KEYWORDS = {"chart", "graph", "diagram", "visual", "pie", "bar", "trend", "plot",
                        "pyramid", "framework", "org chart", "infographic", "illustration"}
    query_lower = query.lower()
    if any(kw in query_lower for kw in _VISUAL_KEYWORDS):
        for i, text in enumerate(texts):
            if "[CHART DESCRIPTION]" in text or "CHART DESCRIPTION" in text:
                rerank_scores[i] += 2.0

    # Sort by rerank score descending, take top 5
    ranked = sorted(zip(rerank_scores, candidates), key=lambda x: x[0], reverse=True)[:5]

    # Format results — backward-compatible keys for agent.py
    formatted = []
    for score, hit in ranked:
        payload = hit.payload
        # Normalize score to 0-1 using sigmoid
        normalized_score = 1 / (1 + math.exp(-score))
        formatted.append({
            "page_num": payload.get("page_start"),
            "page_end": payload.get("page_end"),
            "heading": payload.get("section_heading", ""),
            "sub_heading": payload.get("sub_heading", ""),
            "content_types": [payload.get("content_type", "text")],
            "text_preview": payload.get("chunk_text", ""),
            "context": payload.get("context", ""),
            "relevance_score": round(normalized_score, 4),
        })

    return json.dumps(formatted, indent=2)
