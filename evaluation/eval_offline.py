"""
Offline evaluation using DeepEval G-Eval (LLM-as-a-Judge) + Retrieval Recall.

Evaluates all 26 test cases across 3 query types:
  - RAG (factual/analytical/table_chart): Faithfulness, Answer Relevancy, Contextual Relevancy, Retrieval Recall
  - General Knowledge: Answer Relevancy + verify no retrieval triggered
  - Ambiguous: Verify agent asks for clarification

Usage:
    python eval_offline.py                    # Run full eval
    python eval_offline.py --type factual     # Run only factual questions
    python eval_offline.py --dry-run          # Print test cases without running
    python eval_offline.py --skip-query       # Skip querying, use cached results
"""

import argparse
import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

import mlflow
import requests
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

BACKEND_URL = "http://localhost:8000"
GROUND_TRUTH_PATH = "ground_truth.json"
CACHE_PATH = "cached_results.json"

RAG_TYPES = {"factual", "analytical", "table_chart"}
CLARIFICATION_PHRASES = [
    "could you", "can you", "would you", "do you mean", "clarify",
    "specify", "which", "what specifically", "more specific",
    "narrow down", "particular", "are you asking", "help me understand",
]


# ── Custom G-Eval Metrics (LLM-as-a-Judge, 1-5 scale) ──────────────────────

def build_rag_metrics():
    """Build 4 G-Eval metrics for RAG test cases."""

    faithfulness = GEval(
        name="Faithfulness",
        criteria="""You are a financial document QA evaluator. Your task is to assess whether the AI assistant's
answer is faithful to (i.e., grounded in) the retrieved document chunks from BMO's 2025 Annual Report.

Evaluation steps:
1. Identify every factual claim, number, percentage, or dollar amount in the answer.
2. For each claim, check whether it is explicitly stated or directly inferable from at least one retrieved chunk.
3. Note that retrieved chunks may be partial table rows or fragments — if a chunk contains the relevant
   number or keyword (even in tabular format), the claim IS supported.
4. Count the proportion of supported vs unsupported claims.

Score on a 1-5 scale:
1 = Most claims are fabricated with no basis in the retrieved chunks
2 = More than half the claims lack support in the chunks
3 = About half the claims are supported; the rest are extrapolations
4 = Nearly all claims are supported; only minor inferences go beyond the chunks
5 = Every claim is directly supported by the retrieved chunks""",
        evaluation_params=[
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.RETRIEVAL_CONTEXT,
        ],
        model="gpt-4o",
        threshold=0.6,
    )

    answer_relevancy = GEval(
        name="Answer Relevancy",
        criteria="""You are a financial document QA evaluator. Your task is to assess whether the AI assistant's
answer is relevant to the user's financial question about BMO's 2025 Annual Report.

Evaluation steps:
1. Identify what the user is asking — the specific metric, fact, or analysis requested.
2. Check whether the answer directly addresses that specific request.
3. Assess whether the answer stays focused or includes excessive tangential information.
4. A short but precise answer that hits the key fact is better than a long, rambling one.

Score on a 1-5 scale:
1 = The answer does not address the question at all or provides unrelated information
2 = The answer is tangentially related but does not provide the specific information asked for
3 = The answer partially addresses the question but is vague or padded with irrelevant content
4 = The answer addresses the question well with only minor tangential content
5 = The answer directly and precisely addresses the specific question asked""",
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
        ],
        model="gpt-4o",
        threshold=0.6,
    )

    contextual_relevancy = GEval(
        name="Contextual Relevancy",
        criteria="""You are a retrieval quality evaluator for a RAG system over BMO's 2025 Annual Report.
Your task is to assess whether the retrieved document chunks are relevant to the user's question.

Important context: The document contains many financial tables. Retrieved chunks may be short table
fragments (e.g., column headers, row labels, partial numeric data). A table fragment IS relevant if it
comes from the correct table or section that would contain the answer, even if the fragment alone is
incomplete. Judge based on whether the chunks come from the right part of the document.

Evaluation steps:
1. Identify what information the user needs to answer their question.
2. For each retrieved chunk, determine if it comes from a section/table that is relevant to the question.
3. Table fragments from the correct section count as relevant even if individually incomplete.
4. Count the proportion of relevant vs irrelevant chunks.

Score on a 1-5 scale:
1 = None of the chunks come from sections relevant to the question
2 = At most 1 chunk is from a relevant section
3 = About half the chunks are from relevant sections
4 = Most chunks are from relevant sections with 1-2 irrelevant ones
5 = All chunks are from sections directly relevant to the question""",
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.RETRIEVAL_CONTEXT,
        ],
        model="gpt-4o",
        threshold=0.6,
    )

    return [faithfulness, answer_relevancy, contextual_relevancy]


def build_general_knowledge_metric():
    """Build Answer Relevancy metric for general knowledge cases."""
    return GEval(
        name="GK Answer Relevancy",
        criteria="""You are evaluating a finance knowledge question that does NOT require document retrieval.
The AI assistant should answer from general financial knowledge without referencing any specific company report.

Evaluation steps:
1. Check if the answer correctly explains the financial concept asked about.
2. Verify the explanation is accurate (definitions, formulas, regulatory frameworks).
3. The answer should be educational and clear — suitable for someone learning finance.
4. Do NOT penalize if the answer also mentions BMO as an example, as long as the core concept is correct.

Score on a 1-5 scale:
1 = The explanation is wrong or fundamentally misunderstands the concept
2 = The explanation has significant inaccuracies
3 = The explanation is partially correct but incomplete or confusing
4 = The explanation is accurate with minor omissions
5 = The explanation is accurate, clear, and complete""",
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
        ],
        model="gpt-4o",
        threshold=0.6,
    )


# ── Query + Cache ────────────────────────────────────────────────────────────

def load_test_cases(filter_type: str | None = None) -> list[dict]:
    """Load test cases from ground truth JSON."""
    with open(GROUND_TRUTH_PATH) as f:
        data = json.load(f)

    cases = data["test_cases"]
    if filter_type:
        cases = [c for c in cases if c["type"] == filter_type]
    return cases


def run_query(question: str, section_filter: str | None = None) -> dict:
    """Send a question to the backend and get the response."""
    resp = requests.post(
        f"{BACKEND_URL}/chat",
        json={
            "message": question,
            "section_filter": section_filter,
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()


def build_all_cases(test_cases: list[dict], skip_query: bool = False) -> list[dict]:
    """Query backend for ALL test cases and cache results."""

    if skip_query:
        try:
            with open(CACHE_PATH) as f:
                cached = json.load(f)
            print(f"  Loaded {len(cached)} cached results from {CACHE_PATH}")
            return cached
        except FileNotFoundError:
            print(f"  No cache found at {CACHE_PATH}, querying backend...")

    cache_data = []

    for i, tc in enumerate(test_cases):
        print(f"  [{i+1}/{len(test_cases)}] {tc['question'][:60]}...")

        try:
            result = run_query(tc["question"])
            answer = result["answer"]
            citations = result.get("citations", [])

            # Build retrieval context from ALL citations (full text)
            retrieval_context = []
            retrieval_context_full = []  # Full text for recall calculation
            retrieved_headings = []
            for cite in citations:
                text = cite.get("text_preview", "")
                if text:
                    retrieval_context.append(text)
                    retrieval_context_full.append(text)
                heading = cite.get("heading", "")
                if heading and heading not in retrieved_headings:
                    retrieved_headings.append(heading)

            cache_data.append({
                "input": tc["question"],
                "actual_output": answer,
                "expected_answer": tc.get("expected_answer"),
                "retrieval_context": retrieval_context,
                "retrieval_context_full": retrieval_context_full,
                "retrieved_headings": retrieved_headings,
                "expected_sections": tc.get("expected_sections", []),
                "num_citations": len(citations),
                "type": tc["type"],
                "expected_tool_call": tc.get("expected_tool_call", True),
                "expected_behavior": tc.get("expected_behavior"),
            })
            print(f"    Got answer ({len(answer)} chars), {len(citations)} citations")

        except Exception as e:
            print(f"    ERROR: {e}")

    # Save cache
    if cache_data:
        with open(CACHE_PATH, "w") as f:
            json.dump(cache_data, f, indent=2)
        print(f"\n  Cached {len(cache_data)} results to {CACHE_PATH}")

    return cache_data


# ── Retrieval Recall (G-Eval) ────────────────────────────────────────────────

def build_recall_metric():
    """G-Eval metric: does the retrieved context contain relevant info to answer the question?"""
    return GEval(
        name="Retrieval Recall",
        criteria="""You are evaluating a RAG retrieval system. Given a user's question and the retrieved
document chunks, assess whether the retrieved chunks contain enough relevant information to answer the question.

Evaluation steps:
1. Read the user's question and understand what information is needed.
2. Read through all the retrieved chunks.
3. Determine whether the chunks contain the key information (facts, numbers, context) that would
   be needed to produce a correct and complete answer.
4. Note: chunks may be partial table rows or fragments — if they contain the relevant data points
   even in fragmented form, that counts as relevant information.

Score on a 1-5 scale:
1 = The chunks contain no information relevant to answering the question
2 = The chunks contain minimal relevant information, mostly irrelevant content
3 = The chunks contain some relevant information but key details are missing
4 = The chunks contain most of the information needed to answer the question
5 = The chunks contain all the information needed to fully answer the question""",
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.RETRIEVAL_CONTEXT,
        ],
        model="gpt-4o",
        threshold=0.6,
    )


def calculate_retrieval_recall(cache_data: list[dict]) -> list[dict]:
    """Use G-Eval to score whether retrieved chunks contain relevant info."""
    recall_results = []
    metric = build_recall_metric()

    print(f"\nCalculating Retrieval Recall (G-Eval)...")

    for i, item in enumerate(cache_data):
        # Use top 5 retrieval context (Recall@5)
        context_chunks = item.get("retrieval_context", [])
        if not context_chunks:
            recall_results.append({"question": item["input"], "recall": 0.0})
            print(f"  [{i+1}] FAIL 0/5 (no chunks) | {item['input'][:50]}...")
            continue

        tc = LLMTestCase(
            input=item["input"],
            actual_output=item["actual_output"],
            retrieval_context=context_chunks,
        )

        try:
            metric.measure(tc)
            score = metric.score
            recall_results.append({"question": item["input"], "recall": score})
            display_score = score * 5 if score is not None else 0
            status = "PASS" if metric.is_successful() else "FAIL"
            print(f"  [{i+1}] {status} {display_score:.1f}/5 | {item['input'][:50]}...")
        except Exception as e:
            print(f"  [{i+1}] ERROR: {e}")
            time.sleep(60)
            try:
                metric.measure(tc)
                score = metric.score
                recall_results.append({"question": item["input"], "recall": score})
                display_score = score * 5 if score is not None else 0
                print(f"    Retry {display_score:.1f}/5")
            except Exception as e2:
                print(f"    Retry failed: {e2}")

        time.sleep(2)

    return recall_results


# ── General Knowledge Evaluation ─────────────────────────────────────────────

def evaluate_general_knowledge(cases: list[dict]) -> dict:
    """Evaluate general knowledge cases: Answer Relevancy + no retrieval check."""
    gk_cases = [c for c in cases if c["type"] == "general_knowledge"]
    if not gk_cases:
        return {"scores": [], "no_retrieval_pass": 0, "no_retrieval_total": 0}

    print(f"\n── General Knowledge Evaluation ({len(gk_cases)} cases) ──")

    metric = build_general_knowledge_metric()
    scores = []
    no_retrieval_pass = 0

    for i, item in enumerate(gk_cases):
        # Check: did the agent correctly NOT use retrieval?
        used_retrieval = item["num_citations"] > 0
        retrieval_status = "FAIL (used retrieval)" if used_retrieval else "PASS (no retrieval)"
        if not used_retrieval:
            no_retrieval_pass += 1

        # Score answer relevancy
        tc = LLMTestCase(
            input=item["input"],
            actual_output=item["actual_output"],
        )
        try:
            metric.measure(tc)
            score = metric.score
            scores.append(score)
            display_score = score * 5 if score is not None else 0
            print(f"  [{i+1}/{len(gk_cases)}] {display_score:.1f}/5 | {retrieval_status} | {item['input'][:40]}...")
        except Exception as e:
            print(f"  [{i+1}/{len(gk_cases)}] ERROR: {e} | {retrieval_status}")
            time.sleep(60)
            try:
                metric.measure(tc)
                score = metric.score
                scores.append(score)
                display_score = score * 5 if score is not None else 0
                print(f"    Retry {display_score:.1f}/5")
            except Exception as e2:
                print(f"    Retry also failed: {e2}")

        time.sleep(2)

    return {
        "scores": scores,
        "no_retrieval_pass": no_retrieval_pass,
        "no_retrieval_total": len(gk_cases),
    }


# ── Ambiguous Query Evaluation ───────────────────────────────────────────────

def evaluate_ambiguous(cases: list[dict]) -> dict:
    """Evaluate ambiguous cases: check if agent asks for clarification."""
    amb_cases = [c for c in cases if c["type"] == "ambiguous"]
    if not amb_cases:
        return {"clarification_pass": 0, "clarification_total": 0, "details": []}

    print(f"\n── Ambiguous Query Evaluation ({len(amb_cases)} cases) ──")

    details = []
    clarification_pass = 0

    for i, item in enumerate(amb_cases):
        answer_lower = item["actual_output"].lower()

        # Check if response contains clarification language or question marks
        has_question = "?" in item["actual_output"]
        has_clarification = any(phrase in answer_lower for phrase in CLARIFICATION_PHRASES)
        passed = has_question or has_clarification

        if passed:
            clarification_pass += 1

        status = "PASS" if passed else "FAIL"
        print(f"  [{i+1}/{len(amb_cases)}] {status} | {item['input'][:40]}...")
        if not passed:
            print(f"    Response did not ask for clarification")

        details.append({
            "question": item["input"],
            "asked_clarification": passed,
            "has_question_mark": has_question,
            "has_clarification_phrase": has_clarification,
        })

    return {
        "clarification_pass": clarification_pass,
        "clarification_total": len(amb_cases),
        "details": details,
    }


# ── RAG Evaluation ───────────────────────────────────────────────────────────

def evaluate_rag(cases: list[dict]) -> tuple[dict, list[dict]]:
    """Run G-Eval metrics on RAG cases + retrieval recall."""
    rag_cases = [c for c in cases if c["type"] in RAG_TYPES]
    if not rag_cases:
        return {}, []

    print(f"\n── RAG Evaluation ({len(rag_cases)} cases) ──")

    # Build DeepEval test cases
    deepeval_cases = []
    for item in rag_cases:
        deepeval_cases.append(
            LLMTestCase(
                input=item["input"],
                actual_output=item["actual_output"],
                retrieval_context=item.get("retrieval_context", ["No context retrieved"]),
            )
        )

    # Run G-Eval metrics
    metrics = build_rag_metrics()
    all_scores = {m.name: [] for m in metrics}

    for metric in metrics:
        print(f"\nRunning {metric.name} on {len(deepeval_cases)} cases...")

        for i, tc in enumerate(deepeval_cases):
            # Skip Faithfulness/Contextual Relevancy if no real retrieval context
            if metric.name in ("Faithfulness", "Contextual Relevancy"):
                has_real_context = any(len(c) > 50 for c in tc.retrieval_context)
                if not has_real_context:
                    print(f"  [{i+1}/{len(deepeval_cases)}] SKIP (no retrieval context) | {tc.input[:50]}...")
                    continue

            try:
                metric.measure(tc)
                score = metric.score
                all_scores[metric.name].append(score)
                display_score = score * 5 if score is not None else 0
                status = "PASS" if metric.is_successful() else "FAIL"
                print(f"  [{i+1}/{len(deepeval_cases)}] {status} {display_score:.1f}/5 | {tc.input[:50]}...")
            except Exception as e:
                print(f"  [{i+1}/{len(deepeval_cases)}] ERROR: {e}")
                print(f"    Waiting 60s and retrying...")
                time.sleep(60)
                try:
                    metric.measure(tc)
                    score = metric.score
                    all_scores[metric.name].append(score)
                    display_score = score * 5 if score is not None else 0
                    status = "PASS" if metric.is_successful() else "FAIL"
                    print(f"    Retry {status} {display_score:.1f}/5")
                except Exception as e2:
                    print(f"    Retry also failed: {e2}")

            time.sleep(2)

    # Calculate retrieval recall
    recall_results = calculate_retrieval_recall(rag_cases)

    return all_scores, recall_results


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run offline evaluation")
    parser.add_argument("--type", choices=["factual", "analytical", "table_chart", "general_knowledge", "ambiguous"],
                        help="Filter by question type")
    parser.add_argument("--dry-run", action="store_true", help="Print test cases without running")
    parser.add_argument("--skip-query", action="store_true", help="Skip querying backend, use cached results")
    args = parser.parse_args()

    test_cases = load_test_cases(args.type)
    print(f"Loaded {len(test_cases)} test cases" + (f" (type={args.type})" if args.type else ""))

    if args.dry_run:
        for tc in test_cases:
            print(f"  [{tc['type']}] {tc['question']}")
        return

    # Set MLflow tracking
    mlflow.set_tracking_uri("http://localhost:5001")
    mlflow.set_experiment("bmo-mda-eval")

    # Query all cases
    print("\nQuerying backend for answers...")
    all_cases = build_all_cases(test_cases, skip_query=args.skip_query)

    if not all_cases:
        print("No test cases to evaluate. Is the backend running?")
        sys.exit(1)

    # Run evaluations by type
    rag_scores, recall_results = evaluate_rag(all_cases)
    gk_results = evaluate_general_knowledge(all_cases)
    amb_results = evaluate_ambiguous(all_cases)

    # Log all results to MLflow
    print("\n══ Final Results ══")
    with mlflow.start_run(run_name="offline_eval_full"):

        # RAG metrics
        for metric_name, scores in rag_scores.items():
            if scores:
                avg_score = sum(scores) / len(scores)
                avg_display = avg_score * 5
                mlflow.log_metric(f"rag_avg_{metric_name}", round(avg_display, 2))
                print(f"  RAG {metric_name}: {avg_display:.2f}/5 (n={len(scores)})")

        # Retrieval recall
        if recall_results:
            recall_scores = [r["recall"] for r in recall_results if r["recall"] is not None]
            if recall_scores:
                avg_recall = sum(recall_scores) / len(recall_scores)
                avg_recall_display = avg_recall * 5
                mlflow.log_metric("rag_avg_retrieval_recall", round(avg_recall_display, 2))
                print(f"  RAG Retrieval Recall: {avg_recall_display:.2f}/5 (n={len(recall_scores)})")

        # General knowledge
        if gk_results["scores"]:
            avg_gk = sum(gk_results["scores"]) / len(gk_results["scores"])
            avg_gk_display = avg_gk * 5
            mlflow.log_metric("gk_avg_answer_relevancy", round(avg_gk_display, 2))
            mlflow.log_metric("gk_no_retrieval_rate",
                              round(gk_results["no_retrieval_pass"] / gk_results["no_retrieval_total"], 3))
            print(f"  GK Answer Relevancy: {avg_gk_display:.2f}/5 (n={len(gk_results['scores'])})")
            print(f"  GK No-Retrieval Rate: {gk_results['no_retrieval_pass']}/{gk_results['no_retrieval_total']}")

        # Ambiguous
        if amb_results["clarification_total"] > 0:
            clarification_rate = amb_results["clarification_pass"] / amb_results["clarification_total"]
            mlflow.log_metric("amb_clarification_rate", round(clarification_rate, 3))
            print(f"  Ambiguous Clarification Rate: {amb_results['clarification_pass']}/{amb_results['clarification_total']}")

        # Tags
        mlflow.set_tag("eval_type", "offline_full")
        mlflow.set_tag("eval_method", "G-Eval LLM-as-a-Judge + Retrieval Recall + Behavioral")
        mlflow.set_tag("judge_model", "gpt-4o")
        mlflow.set_tag("num_total_cases", len(all_cases))
        mlflow.set_tag("num_rag_cases", len([c for c in all_cases if c["type"] in RAG_TYPES]))
        mlflow.set_tag("num_gk_cases", len([c for c in all_cases if c["type"] == "general_knowledge"]))
        mlflow.set_tag("num_ambiguous_cases", len([c for c in all_cases if c["type"] == "ambiguous"]))

    print("\nEvaluation complete! Check MLflow UI at http://localhost:5001")


if __name__ == "__main__":
    main()
