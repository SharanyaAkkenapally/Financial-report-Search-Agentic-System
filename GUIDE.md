# BMO MDA Insights Tool — Simple Guide

---

## What is this system?

You built an AI tool that reads BMO's 2025 Annual Report (a 110-page PDF) and answers questions about it.

You ask a question → an AI agent searches the document → gives you an answer with page citations and relevance scores.

---

## What are the 4 containers and what do they do?

| Container | What it does | Where you see it |
|---|---|---|
| **qdrant** | Stores the PDF chunk embeddings (the "memory" of the document) | http://localhost:6333/dashboard |
| **mlflow** | Tracks every question/answer + feedback for monitoring | http://localhost:5001 |
| **backend** | The brain — runs the AI agent, handles API calls | http://localhost:8000 |
| **frontend** | The chat screen you type questions into | http://localhost:8501 |

---

## How to start the system (every time)

```bash
cd ~/Documents/PWC
docker compose up -d
```

Wait ~15 seconds then open: **http://localhost:8501**

---

## Command reference

| Situation | Command |
|---|---|
| Normal start | `docker compose up -d` |
| After changing backend code | `docker compose up -d --build backend` |
| After changing frontend code | `docker compose up -d --build frontend` |
| After changing both | `docker compose up -d --build` |
| Stop (data is safe) | `docker compose down` |
| **NEVER — deletes all embeddings** | ~~`docker compose down -v`~~ |

**Note:** Frontend has no volume mount. Any change to `frontend/app.py` requires `--build frontend`.

---

## How it works

1. You type a question in the chat at http://localhost:8501
2. The frontend sends it to the backend
3. The backend runs the AI agent (GPT-4o)
4. The agent decides: "Do I need to search the document?"
   - **Yes** (BMO-specific question) → embeds query → fetches top 20 chunks from Qdrant → reranks to top 5 → GPT-4o writes answer with citations
   - **No** (general finance question like "what is CET1?") → GPT-4o answers directly
5. Answer returns with page numbers, section headings, and relevance scores

---

## What the agent should do for different questions

| Type of question | What agent should do | Example |
|---|---|---|
| BMO-specific | Search document, cite pages | "What was BMO's net income?" |
| General finance | Answer directly, no search | "What is a CET1 ratio?" |
| Vague/ambiguous | Ask for clarification | "Tell me about risk" |

---

## Correct answers to verify the system is working

| Question | Expected answer |
|---|---|
| What was BMO's net income in 2025? | $8,725M reported / $9,248M adjusted |
| What is BMO's CET1 ratio? | 13.3% |
| What was the provision for credit losses? | $3,617M (down from $3,761M) |
| What was BMO's total revenue? | $36,274M |
| What was net interest income? | $21,487M (10% increase) |
| What was the return on equity? | 10.6% reported / 13.1% adjusted 5-yr avg |
| What was the efficiency ratio? | 58.2% reported / 56.3% adjusted |
| What was EPS? | $11.44 reported (20% increase) |
| What are BMO's total assets? | ~$1.5 trillion |
| Canadian P&C net income? | $3,295M (5% decrease) |
| US P&C net income? | $2,735M (40% increase) |
| Wealth Management net income? | $1,381M (29% increase) |
| Medium-term ROE target? | 15% |

---

## Ingestion — what was done and what's left

Ingestion converts the PDF into searchable chunks stored in Qdrant. It only needs to be re-run if the `qdrant_data` Docker volume was accidentally deleted.

**Current state:** 1090 chunks (606 text + 484 table) in Qdrant. Charts included via GPT-4o Vision (detail: high, dpi: 200).

### To re-run ingestion (if needed)

```bash
# Delete both cache files to force full re-run
rm data/contextual_headers.json
rm data/chart_descriptions.json

# Start containers first
docker compose up -d

# Run ingestion (~30-40 min, ~$1-1.50)
docker compose exec backend python ingest.py
```

**Do NOT delete `data/sections_manifest.json`** — it is manually curated with correct section names and ingest.py is configured to skip overwriting it.

### Ingestion stages
1. `pdftotext -layout` — extracts text + tables from PDF
2. pdfplumber — detects section headings via font size analysis
3. pdf2image + GPT-4o Vision — detects and describes charts, pyramids, diagrams (detail: high, dpi: 200, cached to `data/chart_descriptions.json`)
4. Build sections from headings
5. tiktoken — splits into 512-token chunks, 50-token overlap, tables kept atomic
6. GPT-4o — generates 2-3 sentence context header per chunk (cached to `data/contextual_headers.json`)
7. OpenAI text-embedding-3-small — embeds all chunks → stores in Qdrant

---

## Files in this project and what they do

```
PWC/
├── docker-compose.yml              — 4 services: qdrant, mlflow, backend, frontend
├── .env                            — OPENAI_API_KEY (never share)
├── data/
│   ├── bmo_ar2025_MDA.pdf          — 110-page source PDF
│   ├── sections_manifest.json      — manually curated section names (ingest.py will NOT overwrite)
│   ├── contextual_headers.json     — cached GPT-4o context headers (delete to force re-gen)
│   └── chart_descriptions.json     — cached GPT-4o chart descriptions (delete to force re-gen)
├── backend/
│   ├── Dockerfile                  — Python 3.11 + poppler-utils (for pdftotext + pdf2image)
│   ├── requirements.txt            — all backend dependencies
│   ├── config.py                   — settings: embedding_dim=1536, chunk_size=512, overlap=50
│   ├── ingest.py                   — 7-stage ingestion pipeline
│   ├── prompts.py                  — GPT-4o system prompt with citation format rules
│   ├── tools.py                    — search_documents(): embed → Qdrant top 20 → rerank top 5
│   ├── agent.py                    — OpenAI Agents SDK agent + MLflow tracing (non-fatal)
│   └── main.py                     — FastAPI: /chat, /sections, /feedback, /health
├── frontend/
│   └── app.py                      — Streamlit chat UI: sources expander, 👍/👎 feedback (no section filter)
└── evaluation/
    ├── ground_truth.json           — 26 QA pairs for offline evaluation
    └── eval_offline.py             — DeepEval metrics logged to MLflow
```

---

## Finding feedback in MLflow

Feedback (👍/👎) is logged as MLflow experiment runs, **not** as GenAI traces.

1. Open http://localhost:5001
2. Click **"Model training"** tab (next to "GenAI" at the top)
3. Look for runs named `feedback_<trace_id>`
4. Metric: `user_feedback` (1.0 = positive, 0.0 = negative)

---

## Running offline evaluation

```bash
cd ~/Documents/PWC/evaluation
pip install -r requirements.txt
python eval_offline.py
```

Runs 26 test questions through the live system, scores with DeepEval, logs results to MLflow.
Takes ~15 min, costs ~$2-3.

---

## Known issues and fixes applied

| Issue | Fix applied |
|---|---|
| Qdrant `.search()` removed in new version | Replaced with `.query_points()`, results via `response.points` |
| MLflow rejecting Docker-internal hostnames | Added `--allowed-hosts` to mlflow command in docker-compose.yml |
| Agent failing when MLflow is unreachable | All MLflow calls wrapped in try/except — agent always runs |
| Feedback endpoint returning 500 | Replaced `raise HTTPException` with `pass` in feedback error handling |
| Frontend changes not reflecting | Frontend has no volume mount — must `--build frontend` |
| Sources showing 0% relevance | Removed minimum score filter from backend; frontend filters `score > 0` |
| Chart detection only finding 1 chart | Changed `detail: "low"` → `detail: "high"`, dpi 150 → 200 |
| Chart prompt missing pyramids/diagrams | Updated prompt to include pyramids, infographics, org charts, timelines |
| Section headings missing spaces | Added x-position gap detection in `_detect_headings` to insert spaces correctly |
| Major segments missing from manifest | Manifest manually curated with all 59 sections; ingest.py skips overwriting it |
| Section filter showing garbled names | Section filter dropdown removed from frontend entirely |

---

## API keys

Your `.env` file has:
- `OPENAI_API_KEY` — for GPT-4o agent + embeddings (text-embedding-3-small)

Do not change or share this file.

---

## Cost reference

| Activity | Cost |
|---|---|
| Ingestion with charts (one-time) | ~$1.00 - $1.50 |
| Ingestion without charts | ~$0.45 |
| Each question you ask | ~$0.01 - $0.05 |
| Full offline evaluation (26 questions) | ~$2 - $3 |
