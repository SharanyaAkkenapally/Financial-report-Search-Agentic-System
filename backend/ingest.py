"""
Ingestion pipeline: PDF → text extraction → section detection → chart detection →
chunking → contextual headers → OpenAI embeddings → Qdrant.

Usage:
    python ingest.py                  # Full pipeline
    python ingest.py --skip-embed     # Only extract and chunk (no API calls for embedding)
    python ingest.py --skip-charts    # Skip chart detection (saves ~$0.50-1.00)
"""

import base64
import io
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass, field

import pdfplumber
import tiktoken
from openai import OpenAI
from pdf2image import convert_from_path
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from tenacity import retry, stop_after_attempt, wait_exponential

from config import settings

enc = tiktoken.encoding_for_model("text-embedding-3-small")


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Section:
    heading: str
    sub_heading: str
    start_page: int
    end_page: int
    full_text: str
    pages: list[int] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage 1: Extract text via pdftotext -layout
# ---------------------------------------------------------------------------

def extract_text_poppler(pdf_path: str) -> list[tuple[int, str]]:
    """Extract text from PDF using pdftotext -layout. Returns (page_num, text) tuples."""
    result = subprocess.run(
        ["pdftotext", "-layout", pdf_path, "-"],
        capture_output=True, text=True, check=True,
    )
    # pdftotext separates pages with form-feed character
    pages = result.stdout.split("\x0c")
    # Last element is usually empty after the final form-feed
    if pages and not pages[-1].strip():
        pages = pages[:-1]

    return [(i + 1, text) for i, text in enumerate(pages)]


# ---------------------------------------------------------------------------
# Stage 2: Detect headings via pdfplumber font analysis
# ---------------------------------------------------------------------------

def _fix_spacing(text: str) -> str:
    """Insert spaces before capital letters in concatenated words (PDF encoding artifact)."""
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text).strip()


def _detect_headings(page, lines: list[str]) -> tuple[str | None, str | None]:
    """Detect headings using font size heuristics from character-level data."""
    heading = None
    sub_heading = None

    chars = page.chars
    if not chars:
        return heading, sub_heading

    font_sizes = [round(c["size"], 1) for c in chars if c.get("size")]
    if not font_sizes:
        return heading, sub_heading

    size_counts = Counter(font_sizes)
    body_size = size_counts.most_common(1)[0][0]

    # Group chars by y-position (line), tracking x-position for space detection
    seen_lines = {}
    for c in chars:
        size = round(c["size"], 1)
        if size <= body_size:
            continue
        y_key = round(c["top"], 0)
        if y_key not in seen_lines:
            seen_lines[y_key] = {"chars": [], "size": size}
        seen_lines[y_key]["chars"].append(c)

    sorted_lines = sorted(seen_lines.items(), key=lambda x: x[0])

    for _, info in sorted_lines:
        line_chars = sorted(info["chars"], key=lambda c: c["x0"])
        # Build text with space insertion based on x-position gaps
        text = ""
        for i, c in enumerate(line_chars):
            if i > 0:
                prev = line_chars[i - 1]
                gap = c["x0"] - prev["x1"]
                # If gap is larger than ~half a character width, insert space
                avg_char_width = (c["x1"] - c["x0"]) if (c["x1"] - c["x0"]) > 0 else 4
                if gap > avg_char_width * 0.5:
                    text += " "
            text += c["text"]
        text = text.strip()
        if not text or len(text) < 3:
            continue
        if info["size"] >= body_size + 3:
            heading = text
        elif info["size"] >= body_size + 1:
            sub_heading = text

    return heading, sub_heading


def detect_headings_all_pages(pdf_path: str) -> list[dict]:
    """Extract heading metadata for all pages using pdfplumber."""
    pages_meta = []

    with pdfplumber.open(pdf_path) as pdf:
        current_heading = ""
        current_sub_heading = ""

        for i, page in enumerate(pdf.pages):
            page_num = i + 1
            text = page.extract_text() or ""
            lines = text.strip().split("\n") if text.strip() else []

            heading_found, sub_heading_found = _detect_headings(page, lines)
            if heading_found:
                current_heading = _fix_spacing(heading_found)
                current_sub_heading = ""
            if sub_heading_found:
                current_sub_heading = _fix_spacing(sub_heading_found)

            pages_meta.append({
                "page_num": page_num,
                "heading": current_heading,
                "sub_heading": current_sub_heading,
            })

    return pages_meta


# ---------------------------------------------------------------------------
# Stage 3: Detect and describe charts via GPT-4o vision
# ---------------------------------------------------------------------------

CHART_DETECTION_PROMPT = """Look at this page from BMO Financial Group's 2025 Annual Report (MDA section).

Does this page contain any visual elements such as charts, graphs, plots, diagrams, pyramids, infographics, org charts, timelines, or any non-text visual that communicates data or concepts?

If YES, describe each visual:
- Type (bar chart, line chart, pie chart, pyramid, org chart, infographic, diagram, etc.)
- Title or label
- Key data points and values shown
- Trends or insights the visual communicates

If NO visual elements are present (text-only or pure data tables), respond with exactly: NONE"""


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=2, min=2, max=30))
def _detect_chart_on_page(client: OpenAI, page_num: int, image) -> str | None:
    """Send a page image to GPT-4o to detect and describe charts."""
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=80)
    b64 = base64.b64encode(buf.getvalue()).decode()

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": CHART_DETECTION_PROMPT},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"}},
            ],
        }],
        max_tokens=500,
        temperature=0.0,
    )
    result = response.choices[0].message.content.strip()
    if result.upper() == "NONE":
        return None
    return result


def detect_charts(client: OpenAI, pdf_path: str, cache_path: str = "data/chart_descriptions.json") -> dict[int, str]:
    """Detect charts on all pages. Returns {page_num: description} for pages with charts."""
    # Check cache
    if os.path.exists(cache_path):
        print("  Loading cached chart descriptions...")
        with open(cache_path) as f:
            cached = json.load(f)
        return {int(k): v for k, v in cached.items()}

    print("  Rendering PDF pages as images...")
    images = convert_from_path(pdf_path, dpi=200)

    chart_descriptions = {}
    for i, image in enumerate(images):
        page_num = i + 1
        if page_num % 10 == 0:
            print(f"  Checking page {page_num}/{len(images)} for charts...")
        desc = _detect_chart_on_page(client, page_num, image)
        if desc:
            chart_descriptions[page_num] = desc
            print(f"    Chart found on page {page_num}")
        time.sleep(0.3)  # Rate limiting

    # Cache results
    with open(cache_path, "w") as f:
        json.dump(chart_descriptions, f, indent=2)
    print(f"  Found charts on {len(chart_descriptions)} pages")

    return chart_descriptions


# ---------------------------------------------------------------------------
# Stage 4: Build sections
# ---------------------------------------------------------------------------

def build_sections(
    pages_meta: list[dict],
    page_texts: list[tuple[int, str]],
    chart_descriptions: dict[int, str],
) -> list[Section]:
    """Group pages into sections based on heading changes."""
    text_by_page = {pn: text for pn, text in page_texts}

    sections = []
    current_heading = ""
    current_sub = ""
    current_pages = []
    current_texts = []
    start_page = 1

    for meta in pages_meta:
        pn = meta["page_num"]
        heading = meta["heading"]
        sub = meta["sub_heading"]

        # New section when heading changes
        if heading != current_heading and current_pages:
            full_text = "\n\n".join(current_texts)
            sections.append(Section(
                heading=current_heading,
                sub_heading=current_sub,
                start_page=start_page,
                end_page=current_pages[-1],
                full_text=full_text,
                pages=current_pages[:],
            ))
            current_pages = []
            current_texts = []
            start_page = pn

        current_heading = heading
        current_sub = sub
        current_pages.append(pn)

        # Get page text and append chart description if any
        page_text = text_by_page.get(pn, "")
        if pn in chart_descriptions:
            page_text += f"\n\n[CHART DESCRIPTION]\n{chart_descriptions[pn]}"
        current_texts.append(page_text)

    # Last section
    if current_pages:
        sections.append(Section(
            heading=current_heading,
            sub_heading=current_sub,
            start_page=start_page,
            end_page=current_pages[-1],
            full_text="\n\n".join(current_texts),
            pages=current_pages[:],
        ))

    return sections


def build_sections_manifest(sections: list[Section], output_path: str) -> list[str]:
    """Save unique section headings as manifest."""
    seen = set()
    headings = []
    for s in sections:
        if s.heading and s.heading not in seen:
            seen.add(s.heading)
            headings.append(s.heading)

    import os
    if os.path.exists(output_path):
        print(f"  Manifest already exists at {output_path} — skipping overwrite")
        with open(output_path) as f:
            existing = json.load(f)
        return existing.get("sections", [])

    manifest = {"sections": headings, "total_pages": sum(len(s.pages) for s in sections)}
    with open(output_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"  Saved manifest with {len(headings)} sections to {output_path}")
    return headings


# ---------------------------------------------------------------------------
# Stage 5: Chunking
# ---------------------------------------------------------------------------

def _count_tokens(text: str) -> int:
    return len(enc.encode(text))


def _is_table_line(line: str) -> bool:
    """Heuristic: a line is part of a table if it has multiple groups of spaces (column alignment)."""
    stripped = line.strip()
    if not stripped:
        return False
    # Table lines typically have 3+ spaces between values (column gaps)
    gaps = re.findall(r"  {3,}", stripped)
    return len(gaps) >= 1 and len(stripped) > 20


def _split_text_and_tables(text: str) -> list[dict]:
    """Split text into alternating text and table segments."""
    lines = text.split("\n")
    segments = []
    current_type = None
    current_lines = []

    for line in lines:
        is_table = _is_table_line(line)
        line_type = "table" if is_table else "text"

        if line_type != current_type and current_lines:
            content = "\n".join(current_lines).strip()
            if content:
                segments.append({"type": current_type, "content": content})
            current_lines = []

        current_type = line_type
        current_lines.append(line)

    # Last segment
    if current_lines:
        content = "\n".join(current_lines).strip()
        if content:
            segments.append({"type": current_type, "content": content})

    return segments


def _split_text_with_overlap(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    """Split text into chunks by paragraphs with token-based overlap."""
    paragraphs = re.split(r"\n\s*\n", text)
    paragraphs = [p.strip() for p in paragraphs if p.strip()]

    chunks = []
    current_chunk = []
    current_tokens = 0

    for para in paragraphs:
        para_tokens = _count_tokens(para)

        if current_tokens + para_tokens > max_tokens and current_chunk:
            chunks.append("\n\n".join(current_chunk))

            # Build overlap from end of current chunk
            overlap_text = ""
            overlap_count = 0
            for prev_para in reversed(current_chunk):
                prev_tokens = _count_tokens(prev_para)
                if overlap_count + prev_tokens > overlap_tokens:
                    break
                overlap_text = prev_para + "\n\n" + overlap_text if overlap_text else prev_para
                overlap_count += prev_tokens

            current_chunk = [overlap_text] if overlap_text else []
            current_tokens = overlap_count

        current_chunk.append(para)
        current_tokens += para_tokens

    if current_chunk:
        chunks.append("\n\n".join(current_chunk))

    return chunks


def _split_large_table(table_text: str, max_tokens: int) -> list[str]:
    """Split a large table by row groups, repeating the header in each chunk."""
    lines = table_text.split("\n")
    if len(lines) <= 3:
        return [table_text]

    # First 2 lines are typically header + separator or just header
    header_lines = []
    for line in lines:
        header_lines.append(line)
        if len(header_lines) >= 2:
            break

    header = "\n".join(header_lines)
    header_tokens = _count_tokens(header)
    data_lines = lines[len(header_lines):]

    chunks = []
    current_rows = []
    current_tokens = header_tokens

    for row in data_lines:
        row_tokens = _count_tokens(row)
        if current_tokens + row_tokens > max_tokens and current_rows:
            chunks.append(header + "\n" + "\n".join(current_rows))
            current_rows = []
            current_tokens = header_tokens

        current_rows.append(row)
        current_tokens += row_tokens

    if current_rows:
        chunks.append(header + "\n" + "\n".join(current_rows))

    return chunks


def chunk_section(section: Section, max_tokens: int, overlap_tokens: int) -> list[dict]:
    """Split a section into chunks with metadata."""
    segments = _split_text_and_tables(section.full_text)
    chunks = []

    for segment in segments:
        if segment["type"] == "table":
            table_tokens = _count_tokens(segment["content"])
            if table_tokens <= max_tokens:
                chunks.append({
                    "text": segment["content"],
                    "type": "table",
                })
            else:
                for tc in _split_large_table(segment["content"], max_tokens):
                    chunks.append({"text": tc, "type": "table"})
        else:
            for tc in _split_text_with_overlap(segment["content"], max_tokens, overlap_tokens):
                if tc.strip():
                    chunks.append({"text": tc, "type": "text"})

    # Attach section metadata
    for i, chunk in enumerate(chunks):
        chunk["chunk_index"] = i
        chunk["section_heading"] = section.heading
        chunk["sub_heading"] = section.sub_heading
        chunk["start_page"] = section.start_page
        chunk["end_page"] = section.end_page

    return chunks


# ---------------------------------------------------------------------------
# Stage 6: Contextual headers via GPT-4o
# ---------------------------------------------------------------------------

CONTEXT_SYSTEM_PROMPT = """You are helping improve search retrieval for BMO Financial Group's 2025 Annual Report (Management's Discussion and Analysis).

Below is the full text of a section from the report:

<section>
Section: {heading}
Sub-section: {sub_heading}

{section_text}
</section>"""

CONTEXT_USER_PROMPT = """<chunk>
{chunk_text}
</chunk>

Write a 2-3 sentence context description that:
1. Identifies which document, section, and topic this chunk belongs to
2. Summarizes what specific information this chunk contains
3. Uses key financial terms that someone might search for

Return ONLY the context description, nothing else."""


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=2, min=2, max=30))
def _generate_context_for_chunk(client: OpenAI, section: Section, chunk_text: str) -> str:
    """Generate contextual header for a single chunk."""
    # Truncate section text to fit context window (keep first ~6000 tokens)
    section_text = section.full_text
    section_tokens = _count_tokens(section_text)
    if section_tokens > 6000:
        # Truncate to ~6000 tokens
        encoded = enc.encode(section_text)[:6000]
        section_text = enc.decode(encoded) + "\n... [section truncated]"

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {
                "role": "system",
                "content": CONTEXT_SYSTEM_PROMPT.format(
                    heading=section.heading,
                    sub_heading=section.sub_heading,
                    section_text=section_text,
                ),
            },
            {
                "role": "user",
                "content": CONTEXT_USER_PROMPT.format(chunk_text=chunk_text),
            },
        ],
        max_tokens=200,
        temperature=0.0,
    )
    return response.choices[0].message.content.strip()


def generate_contextual_headers(
    client: OpenAI,
    sections: list[Section],
    all_chunks: list[dict],
    cache_path: str = "data/contextual_headers.json",
) -> None:
    """Generate and attach contextual headers to all chunks. Modifies chunks in-place."""
    # Check cache
    if os.path.exists(cache_path):
        print("  Loading cached contextual headers...")
        with open(cache_path) as f:
            cached = json.load(f)
        for i, chunk in enumerate(all_chunks):
            if str(i) in cached:
                chunk["context"] = cached[str(i)]
                chunk["embedding_text"] = cached[str(i)] + "\n\n" + chunk["text"]
            else:
                chunk["context"] = ""
                chunk["embedding_text"] = chunk["text"]
        return

    # Build section lookup
    section_map = {}
    for s in sections:
        section_map[s.heading] = s

    contexts = {}
    for i, chunk in enumerate(all_chunks):
        section = section_map.get(chunk["section_heading"])
        if not section:
            chunk["context"] = ""
            chunk["embedding_text"] = chunk["text"]
            continue

        context = _generate_context_for_chunk(client, section, chunk["text"])
        chunk["context"] = context
        chunk["embedding_text"] = context + "\n\n" + chunk["text"]
        contexts[str(i)] = context

        if (i + 1) % 25 == 0:
            print(f"  Contextualized {i + 1}/{len(all_chunks)} chunks")
            # Save partial cache
            with open(cache_path, "w") as f:
                json.dump(contexts, f, indent=2)

        time.sleep(0.2)  # Rate limiting

    # Save final cache
    with open(cache_path, "w") as f:
        json.dump(contexts, f, indent=2)


# ---------------------------------------------------------------------------
# Stage 7: Embed and store in Qdrant
# ---------------------------------------------------------------------------

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
def _embed_batch(client: OpenAI, texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts using OpenAI text-embedding-3-small."""
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts,
    )
    return [item.embedding for item in response.data]


def embed_all_chunks(client: OpenAI, chunks: list[dict]) -> list[list[float]]:
    """Embed all chunks in batches."""
    all_embeddings = []
    batch_size = 100

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        texts = [c["embedding_text"] for c in batch]
        embeddings = _embed_batch(client, texts)
        all_embeddings.extend(embeddings)
        if start + batch_size < len(chunks):
            print(f"  Embedded {start + batch_size}/{len(chunks)} chunks")

    return all_embeddings


def store_in_qdrant(chunks: list[dict], embeddings: list[list[float]]):
    """Create Qdrant collection and store chunk embeddings with metadata."""
    client = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)

    # Recreate collection
    if client.collection_exists(settings.collection_name):
        client.delete_collection(settings.collection_name)

    client.create_collection(
        collection_name=settings.collection_name,
        vectors_config=VectorParams(
            size=settings.embedding_dim,
            distance=Distance.COSINE,
        ),
    )

    points = []
    for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
        points.append(
            PointStruct(
                id=i + 1,
                vector=emb,
                payload={
                    "chunk_id": i + 1,
                    "chunk_index": chunk["chunk_index"],
                    "section_heading": chunk["section_heading"],
                    "sub_heading": chunk["sub_heading"],
                    "page_start": chunk["start_page"],
                    "page_end": chunk["end_page"],
                    "content_type": chunk["type"],
                    "context": chunk.get("context", ""),
                    "chunk_text": chunk["text"],
                },
            )
        )

    # Upsert in batches
    batch_size = 100
    for start in range(0, len(points), batch_size):
        batch = points[start:start + batch_size]
        client.upsert(collection_name=settings.collection_name, points=batch)

    info = client.get_collection(settings.collection_name)
    print(f"  Qdrant collection '{settings.collection_name}': {info.points_count} points")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_ingestion(skip_embed: bool = False, skip_charts: bool = False):
    """Run the full ingestion pipeline."""
    pdf_path = settings.pdf_path
    client = OpenAI(api_key=settings.openai_api_key)

    print(f"Starting ingestion for: {pdf_path}")

    # Stage 1: Extract text via poppler
    print("\n[1/7] Extracting text via pdftotext -layout...")
    page_texts = extract_text_poppler(pdf_path)
    print(f"  Extracted {len(page_texts)} pages")

    # Stage 2: Detect headings via pdfplumber
    print("\n[2/7] Detecting headings via pdfplumber...")
    pages_meta = detect_headings_all_pages(pdf_path)
    print(f"  Detected headings for {len(pages_meta)} pages")
    for p in pages_meta[:5]:
        print(f"    Page {p['page_num']}: {p['heading'][:50] if p['heading'] else '(no heading)'}")

    # Stage 3: Detect charts via GPT-4o vision
    chart_descriptions = {}
    if not skip_charts:
        print("\n[3/7] Detecting charts via GPT-4o vision...")
        chart_descriptions = detect_charts(client, pdf_path)
    else:
        print("\n[3/7] Skipping chart detection (--skip-charts)")

    # Stage 4: Build sections
    print("\n[4/7] Building sections...")
    sections = build_sections(pages_meta, page_texts, chart_descriptions)
    print(f"  Built {len(sections)} sections")
    for s in sections[:5]:
        print(f"    {s.heading[:50]} (pages {s.start_page}-{s.end_page})")

    # Save manifest
    build_sections_manifest(sections, settings.manifest_path)

    # Stage 5: Chunking
    print("\n[5/7] Chunking sections...")
    all_chunks = []
    for section in sections:
        section_chunks = chunk_section(
            section,
            max_tokens=settings.chunk_size_tokens,
            overlap_tokens=settings.chunk_overlap_tokens,
        )
        all_chunks.extend(section_chunks)
    print(f"  Created {len(all_chunks)} chunks")
    # Summary by type
    text_count = sum(1 for c in all_chunks if c["type"] == "text")
    table_count = sum(1 for c in all_chunks if c["type"] == "table")
    print(f"    Text chunks: {text_count}, Table chunks: {table_count}")

    if skip_embed:
        print("\n--skip-embed set, stopping before embedding.")
        return all_chunks

    # Stage 6: Generate contextual headers
    print("\n[6/7] Generating contextual headers via GPT-4o...")
    generate_contextual_headers(client, sections, all_chunks)
    print(f"  Contextualized {len(all_chunks)} chunks")

    # Stage 7: Embed and store
    print("\n[7/7] Embedding and storing in Qdrant...")
    embeddings = embed_all_chunks(client, all_chunks)
    store_in_qdrant(all_chunks, embeddings)

    print(f"\nIngestion complete! {len(all_chunks)} chunks stored in Qdrant.")
    return all_chunks


if __name__ == "__main__":
    skip_embed = "--skip-embed" in sys.argv
    skip_charts = "--skip-charts" in sys.argv
    run_ingestion(skip_embed=skip_embed, skip_charts=skip_charts)
