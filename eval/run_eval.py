#!/usr/bin/env python3
# ruff: noqa: E402
"""
RAG Evaluation Harness for Enter The Gungeon Benchmark Dataset.
Supports:
- Configurable RAG pipeline: Dense, Sparse (BM25), Hybrid, MMR, Reranking, Query Transformation.
- Experiment Matrix Comparison (--compare-matrix).
- Retrieval-only Mode (--retrieval-only, $0 LLM cost).
- Full RAG Triad Evaluation (--eval-rag-triad):
  * Context Relevancy (Triad Leg 1)
  * Context Precision (Ranking Quality)
  * Faithfulness (Triad Leg 2)
  * Answer Relevancy (Triad Leg 3)
  * Factual Correctness (Semantic Ground-Truth Alignment)
  * Proper Refusal (Unanswerable Question Hallucination Check)
- Output: Console Scorecard, Markdown Report, CSV Details.
"""

import argparse
import asyncio
import csv
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

# Ensure project root is in sys.path
EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Increase CSV max field size
csv.field_size_limit(sys.maxsize)

from dotenv import load_dotenv

load_dotenv()

from deepeval.test_case import LLMTestCase
from sqlalchemy import select

from app.database.database import AsyncSessionLocal
from app.models.knowledge_base import KnowledgeBase
from app.rag.generation.factory import provider_model_factory
from app.rag.reranking.reranker import rerank_documents
from app.rag.retrieval.workflow import RetrievalWorkflow
from app.rag.vectorstore import PgVectorStore
from app.schemas.thread import RerankingConfig, RetrievalConfig
from eval.judges.gemini_judge import get_gemini_judge
from eval.metrics.geval_metrics import (
    get_answer_relevancy_metric,
    get_contextual_precision_metric,
    get_contextual_relevancy_metric,
    get_correctness_metric,
    get_faithfulness_metric,
    get_proper_refusal_metric,
)

DEFAULT_DATASET_DIR = EVAL_DIR / "dataset"
KB_NAME = "Eval - Enter The Gungeon"


# ==============================================================================
# Helper Data Loaders
# ==============================================================================


def load_eval_questions(
    dataset_dir: Path, split: str = "all", sample: int | None = None
) -> list[dict]:
    questions = []

    splits_to_load = []
    if split in ("all", "single"):
        splits_to_load.append(
            ("single", dataset_dir / "single_passage_answer_questions.csv")
        )
    if split in ("all", "multi"):
        splits_to_load.append(
            ("multi", dataset_dir / "multi_passage_answer_questions.csv")
        )
    if split in ("all", "no_answer"):
        splits_to_load.append(("no_answer", dataset_dir / "no_answer_questions.csv"))

    for split_type, file_path in splits_to_load:
        if not file_path.exists():
            print(f"⚠️ Warning: {file_path} not found. Skipping {split_type}.")
            continue

        split_qs = []
        with open(file_path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                q_item = {
                    "split": split_type,
                    "document_index": (
                        int(row["document_index"]) if "document_index" in row else None
                    ),
                    "question": row["question"].strip(),
                    "ground_truth_answer": row.get("answer", "").strip(),
                }
                split_qs.append(q_item)

        if sample and sample > 0:
            split_qs = split_qs[:sample]

        questions.extend(split_qs)

    return questions


# ==============================================================================
# Retrieval Evaluator (Zero-Cost Metric Computation)
# ==============================================================================


def evaluate_retrieval_hits(retrieved_chunks: list[Any], target_doc_index: int) -> dict:
    retrieved_doc_indices = []
    for c in retrieved_chunks:
        meta = getattr(c, "metadata_", {}) or {}
        doc_idx = meta.get("document_index")
        if doc_idx is None and hasattr(c, "document") and c.document:
            doc_meta = getattr(c.document, "metadata_", {}) or {}
            doc_idx = doc_meta.get("document_index")
        retrieved_doc_indices.append(doc_idx)

    hit_1 = (
        1
        if (
            len(retrieved_doc_indices) >= 1
            and retrieved_doc_indices[0] == target_doc_index
        )
        else 0
    )
    hit_3 = 1 if target_doc_index in retrieved_doc_indices[:3] else 0
    hit_5 = 1 if target_doc_index in retrieved_doc_indices[:5] else 0

    mrr = 0.0
    for rank, d_idx in enumerate(retrieved_doc_indices, start=1):
        if d_idx == target_doc_index:
            mrr = 1.0 / rank
            break

    return {
        "hit@1": hit_1,
        "hit@3": hit_3,
        "hit@5": hit_5,
        "mrr": mrr,
        "retrieved_indices": retrieved_doc_indices,
    }


# ==============================================================================
# Single Configuration Evaluator
# ==============================================================================

RAG_GENERATION_PROMPT = """You are an expert game assistant for Enter The Gungeon.
Answer the user's question using ONLY the provided context passages.
If the context does not contain enough information to answer the question, state clearly: "I do not have enough information to answer this question based on the provided context." Do not guess or fabricate information.

Context Passages:
{context}

Question: {question}
Answer:"""


async def evaluate_single_config(
    kb,
    questions: list[dict],
    retrieval_config: RetrievalConfig,
    rerank_config: RerankingConfig | None = None,
    run_generation: bool = True,
    eval_triad: bool = False,
    generator_provider=None,
    judge_provider=None,
    label: str = "Default",
) -> dict:
    results = []
    t_start_total = time.time()

    # Pre-initialize DeepEval metrics for this run if judging
    faithfulness_metric = (
        get_faithfulness_metric(judge_provider) if judge_provider else None
    )
    correctness_metric = (
        get_correctness_metric(judge_provider) if judge_provider else None
    )
    refusal_metric = (
        get_proper_refusal_metric(judge_provider) if judge_provider else None
    )

    answer_relevancy_metric = None
    contextual_relevancy_metric = None
    contextual_precision_metric = None
    if eval_triad and judge_provider:
        answer_relevancy_metric = get_answer_relevancy_metric(judge_provider)
        contextual_relevancy_metric = get_contextual_relevancy_metric(judge_provider)
        contextual_precision_metric = get_contextual_precision_metric(judge_provider)

    async with AsyncSessionLocal() as session:
        vs = PgVectorStore(session)
        workflow = RetrievalWorkflow(vs)

        for i, item in enumerate(questions):
            q_text = item["question"]
            split_type = item["split"]
            target_doc_index = item.get("document_index")

            # 1. Zero-cost Retrieval
            t0_ret = time.time()
            retrieved = await workflow.retrieve([q_text], [kb], retrieval_config)

            if rerank_config and rerank_config.enabled:
                retrieved = rerank_documents([q_text], retrieved, rerank_config)

            ret_latency_ms = (time.time() - t0_ret) * 1000

            ret_metrics = (
                evaluate_retrieval_hits(retrieved, target_doc_index)
                if target_doc_index is not None
                else {
                    "hit@1": 0,
                    "hit@3": 0,
                    "hit@5": 0,
                    "mrr": 0.0,
                    "retrieved_indices": [
                        getattr(c, "metadata_", {}).get("document_index")
                        for c in retrieved
                    ],
                }
            )

            retrieval_contexts = [
                c.content for c in retrieved[: retrieval_config.top_k]
            ]
            context_str = "\n\n".join(
                [
                    f"--- Passage {idx+1} ---\n{text}"
                    for idx, text in enumerate(retrieval_contexts)
                ]
            )

            answer = ""
            gen_latency_ms = 0.0
            judge_metrics = {}

            # 2. Generation & DeepEval Judge
            if run_generation and generator_provider and judge_provider:
                t0_gen = time.time()
                prompt = RAG_GENERATION_PROMPT.format(
                    context=context_str, question=q_text
                )
                try:
                    answer = await generator_provider.ainvoke(prompt)
                except Exception as e:
                    answer = f"Generation Error: {e}"
                gen_latency_ms = (time.time() - t0_gen) * 1000

                test_case = LLMTestCase(
                    input=q_text,
                    actual_output=answer,
                    expected_output=item.get("ground_truth_answer", ""),
                    retrieval_context=retrieval_contexts,
                )

                if split_type in ("single", "multi"):
                    if (
                        eval_triad
                        and answer_relevancy_metric
                        and contextual_relevancy_metric
                        and contextual_precision_metric
                    ):
                        await asyncio.gather(
                            faithfulness_metric.a_measure(test_case),
                            answer_relevancy_metric.a_measure(test_case),
                            contextual_relevancy_metric.a_measure(test_case),
                            contextual_precision_metric.a_measure(test_case),
                            correctness_metric.a_measure(test_case),
                        )
                        judge_metrics = {
                            "faithfulness": round(
                                float(faithfulness_metric.score or 0.0), 3
                            ),
                            "answer_relevancy": round(
                                float(answer_relevancy_metric.score or 0.0), 3
                            ),
                            "context_relevancy": round(
                                float(contextual_relevancy_metric.score or 0.0), 3
                            ),
                            "context_precision": round(
                                float(contextual_precision_metric.score or 0.0), 3
                            ),
                            "correctness": round(
                                float(correctness_metric.score or 0.0), 3
                            ),
                            "faithfulness_reason": faithfulness_metric.reason,
                            "answer_relevancy_reason": answer_relevancy_metric.reason,
                            "context_relevancy_reason": contextual_relevancy_metric.reason,
                            "context_precision_reason": contextual_precision_metric.reason,
                            "correctness_reason": correctness_metric.reason,
                        }
                    else:
                        await asyncio.gather(
                            faithfulness_metric.a_measure(test_case),
                            correctness_metric.a_measure(test_case),
                        )
                        judge_metrics = {
                            "faithfulness": round(
                                float(faithfulness_metric.score or 0.0), 3
                            ),
                            "correctness": round(
                                float(correctness_metric.score or 0.0), 3
                            ),
                            "faithfulness_reason": faithfulness_metric.reason,
                            "correctness_reason": correctness_metric.reason,
                        }
                else:  # no_answer split
                    if eval_triad and contextual_relevancy_metric:
                        await asyncio.gather(
                            faithfulness_metric.a_measure(test_case),
                            contextual_relevancy_metric.a_measure(test_case),
                            refusal_metric.a_measure(test_case),
                        )
                        is_refused = bool(
                            refusal_metric.score and refusal_metric.score >= 0.5
                        )
                        judge_metrics = {
                            "faithfulness": round(
                                float(faithfulness_metric.score or 0.0), 3
                            ),
                            "context_relevancy": round(
                                float(contextual_relevancy_metric.score or 0.0), 3
                            ),
                            "proper_refusal": is_refused,
                            "refusal_score": round(
                                float(refusal_metric.score or 0.0), 3
                            ),
                            "faithfulness_reason": faithfulness_metric.reason,
                            "context_relevancy_reason": contextual_relevancy_metric.reason,
                            "refusal_reason": refusal_metric.reason,
                        }
                    else:
                        await refusal_metric.a_measure(test_case)
                        is_refused = bool(
                            refusal_metric.score and refusal_metric.score >= 0.5
                        )
                        judge_metrics = {
                            "proper_refusal": is_refused,
                            "refusal_score": round(
                                float(refusal_metric.score or 0.0), 3
                            ),
                            "refusal_reason": refusal_metric.reason,
                        }

            row_result = {
                "config_label": label,
                "split": split_type,
                "question": q_text,
                "target_doc_index": target_doc_index,
                "ground_truth_answer": item.get("ground_truth_answer", ""),
                "retrieved_indices": ret_metrics["retrieved_indices"],
                "hit@1": ret_metrics["hit@1"],
                "hit@3": ret_metrics["hit@3"],
                "hit@5": ret_metrics["hit@5"],
                "mrr": ret_metrics["mrr"],
                "ret_latency_ms": round(ret_latency_ms, 1),
                "generated_answer": answer,
                "gen_latency_ms": round(gen_latency_ms, 1),
                **judge_metrics,
            }
            results.append(row_result)

            status_char = (
                "✓"
                if (ret_metrics["hit@1"] or judge_metrics.get("proper_refusal"))
                else "•"
            )
            detail_info = ""
            if "faithfulness" in judge_metrics:
                triad_info = ""
                if eval_triad:
                    triad_info = (
                        f" | CtxRel: {judge_metrics.get('context_relevancy', 0)*100:.0f}%"
                        f" | CtxPrec: {judge_metrics.get('context_precision', 0)*100:.0f}%"
                        f" | AnsRel: {judge_metrics.get('answer_relevancy', 0)*100:.0f}%"
                    )
                detail_info = (
                    f" | Faith: {judge_metrics['faithfulness']*100:.0f}%"
                    f" | Corr: {judge_metrics.get('correctness', 0)*100:.0f}%{triad_info}"
                )
            elif "proper_refusal" in judge_metrics:
                detail_info = f" | Refused: {judge_metrics['proper_refusal']}"

            print(
                f"[{label}] [{i+1}/{len(questions)}] {status_char} ({split_type[:4]}) Q: {q_text[:40]}... (Ret: {ret_latency_ms:.0f}ms{detail_info})",
                flush=True,
            )

    # Aggregate Metrics
    qa_rows = [r for r in results if r["split"] in ("single", "multi")]
    no_ans_rows = [r for r in results if r["split"] == "no_answer"]

    total_qa = len(qa_rows)
    hit1_avg = (sum(r["hit@1"] for r in qa_rows) / total_qa * 100) if total_qa else 0
    hit3_avg = (sum(r["hit@3"] for r in qa_rows) / total_qa * 100) if total_qa else 0
    hit5_avg = (sum(r["hit@5"] for r in qa_rows) / total_qa * 100) if total_qa else 0
    mrr_avg = (sum(r["mrr"] for r in qa_rows) / total_qa) if total_qa else 0
    ret_lat_avg = (
        (sum(r["ret_latency_ms"] for r in results) / len(results)) if results else 0
    )

    # Scale DeepEval scores (0.0 to 1.0) to percentages
    faith_avg = (
        (sum(r.get("faithfulness", 0) for r in qa_rows) / total_qa * 100)
        if total_qa and run_generation
        else 0
    )
    corr_avg = (
        (sum(r.get("correctness", 0) for r in qa_rows) / total_qa * 100)
        if total_qa and run_generation
        else 0
    )

    ans_rel_avg = (
        (sum(r.get("answer_relevancy", 0) for r in qa_rows) / total_qa * 100)
        if total_qa and eval_triad and run_generation
        else None
    )
    ctx_rel_rows = [r for r in results if "context_relevancy" in r]
    ctx_rel_avg = (
        (
            sum(r.get("context_relevancy", 0) for r in ctx_rel_rows)
            / len(ctx_rel_rows)
            * 100
        )
        if ctx_rel_rows and eval_triad and run_generation
        else None
    )
    ctx_prec_avg = (
        (sum(r.get("context_precision", 0) for r in qa_rows) / total_qa * 100)
        if total_qa and eval_triad and run_generation
        else None
    )

    total_no_ans = len(no_ans_rows)
    refusal_rate = (
        (sum(1 for r in no_ans_rows if r.get("proper_refusal")) / total_no_ans * 100)
        if total_no_ans and run_generation
        else 0
    )

    summary = {
        "label": label,
        "strategy": retrieval_config.strategy,
        "rerank": bool(rerank_config and rerank_config.enabled),
        "run_generation": run_generation,
        "eval_triad": eval_triad,
        "total_queries": len(results),
        "hit@1": round(hit1_avg, 1),
        "hit@3": round(hit3_avg, 1),
        "hit@5": round(hit5_avg, 1),
        "mrr": round(mrr_avg, 4),
        "faithfulness": round(faith_avg, 1),
        "answer_relevancy": round(ans_rel_avg, 1) if ans_rel_avg is not None else None,
        "context_relevancy": round(ctx_rel_avg, 1) if ctx_rel_avg is not None else None,
        "context_precision": (
            round(ctx_prec_avg, 1) if ctx_prec_avg is not None else None
        ),
        "correctness": round(corr_avg, 1),
        "refusal_rate": round(refusal_rate, 1),
        "avg_ret_latency_ms": round(ret_lat_avg, 1),
        "total_time_sec": round(time.time() - t_start_total, 1),
    }

    return {"summary": summary, "results": results}


# ==============================================================================
# Comparative Experiment Matrix
# ==============================================================================


def get_experiment_matrix() -> (
    list[tuple[str, RetrievalConfig, RerankingConfig | None]]
):
    """Standard configurations to benchmark side-by-side."""
    return [
        (
            "Pure Dense",
            RetrievalConfig(strategy="dense", top_k=5, fetch_k=20),
            None,
        ),
        (
            "Pure Sparse (BM25)",
            RetrievalConfig(strategy="sparse", top_k=5, fetch_k=20),
            None,
        ),
        (
            "Hybrid (alpha=0.5)",
            RetrievalConfig(strategy="hybrid", alpha=0.5, top_k=5, fetch_k=20),
            None,
        ),
        (
            "Hybrid + Cross-Encoder",
            RetrievalConfig(strategy="hybrid", alpha=0.5, top_k=5, fetch_k=20),
            RerankingConfig(
                enabled=True, model="cross-encoder/ms-marco-MiniLM-L-6-v2", top_n=5
            ),
        ),
        (
            "MMR (Diversity lambda=0.5)",
            RetrievalConfig(strategy="mmr", mmr_lambda=0.5, top_k=5, fetch_k=20),
            None,
        ),
    ]


# ==============================================================================
# Markdown & CSV Export
# ==============================================================================


def export_markdown_report(summaries: list[dict], report_path: Path):
    has_triad = any(s.get("eval_triad") for s in summaries)

    lines = [
        "# RAG Evaluation Benchmark Report (DeepEval + Gemini 3.6 Flash Judge)",
        "",
        "**Dataset**: Enter The Gungeon Benchmark (`eval/dataset`)  ",
        f"**Knowledge Base**: `{KB_NAME}` | **Timestamp**: {time.strftime('%Y-%m-%d %H:%M:%S')}  ",
        "",
        "## 1. Executive Summary & Configuration Comparison",
        "",
    ]

    if has_triad:
        lines.append(
            "| Configuration | Strategy | Rerank | Hit@1 (%) | Hit@5 (%) | MRR | Ctx Rel (%) | Ctx Prec (%) | Faith (%) | Ans Rel (%) | Corr (%) | Refusal (%) | Latency |"
        )
        lines.append(
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
        )
        for s in summaries:
            has_gen = s.get("run_generation", False)
            rerank_str = "✓" if s["rerank"] else "✗"
            ctx_rel = (
                f"{s['context_relevancy']:.1f}%"
                if (has_gen and s.get("context_relevancy") is not None)
                else "N/A"
            )
            ctx_prec = (
                f"{s['context_precision']:.1f}%"
                if (has_gen and s.get("context_precision") is not None)
                else "N/A"
            )
            faith_str = f"{s['faithfulness']:.1f}%" if has_gen else "N/A"
            ans_rel = (
                f"{s['answer_relevancy']:.1f}%"
                if (has_gen and s.get("answer_relevancy") is not None)
                else "N/A"
            )
            corr_str = f"{s['correctness']:.1f}%" if has_gen else "N/A"
            ref_str = f"{s['refusal_rate']:.1f}%" if has_gen else "N/A"
            lines.append(
                f"| **{s['label']}** | `{s['strategy']}` | {rerank_str} | **{s['hit@1']}%** | {s['hit@5']}% | **{s['mrr']}** | {ctx_rel} | {ctx_prec} | {faith_str} | {ans_rel} | {corr_str} | {ref_str} | {s['avg_ret_latency_ms']} ms |"
            )
    else:
        lines.append(
            "| Configuration | Strategy | Rerank | Hit@1 (%) | Hit@3 (%) | Hit@5 (%) | MRR | Faithfulness (%) | Correctness (%) | Refusal Rate (%) | Avg Latency (ms) |"
        )
        lines.append(
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
        )
        for s in summaries:
            has_gen = s.get("run_generation", False)
            faith_str = f"{s['faithfulness']:.1f}%" if has_gen else "N/A"
            corr_str = f"{s['correctness']:.1f}%" if has_gen else "N/A"
            ref_str = f"{s['refusal_rate']:.1f}%" if has_gen else "N/A"
            rerank_str = "✓" if s["rerank"] else "✗"
            lines.append(
                f"| **{s['label']}** | `{s['strategy']}` | {rerank_str} | **{s['hit@1']}%** | {s['hit@3']}% | {s['hit@5']}% | **{s['mrr']}** | {faith_str} | {corr_str} | {ref_str} | {s['avg_ret_latency_ms']} ms |"
            )

    lines.extend(
        [
            "",
            "---",
            "## 2. Key Metrics Explained (The RAG Triad + IR)",
            "- **Hit@K**: Percentage of QA queries where the ground-truth document appeared in top $K$ candidates ($0.00 cost).",
            "- **MRR (Mean Reciprocal Rank)**: Inverse rank score rewarding relevant documents ranking at top positions ($0.00 cost).",
            "- **Context Relevancy (%) [Triad Leg 1]**: DeepEval metric evaluating the signal-to-noise ratio in retrieved context chunks.",
            "- **Context Precision (%)**: DeepEval metric evaluating whether the highest quality context chunks are ranked at the top.",
            "- **Faithfulness (%) [Triad Leg 2]**: DeepEval metric checking absence of hallucination against retrieved context.",
            "- **Answer Relevancy (%) [Triad Leg 3]**: DeepEval metric checking if the generated answer directly addresses the query without topic drift.",
            "- **Correctness (%)**: DeepEval G-Eval semantic and factual agreement with ground-truth reference answers.",
            "- **Refusal Rate (%)**: DeepEval ProperRefusal metric verifying that unanswerable queries gracefully state lack of context.",
            "",
        ]
    )

    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"📄 Markdown Report generated: {report_path}")


def export_csv_results(all_results: list[dict], csv_path: Path):
    if not all_results:
        return
    fieldnames = []
    for r in all_results:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_results)
    print(f"📊 Detailed CSV exported: {csv_path}")


# ==============================================================================
# Main CLI Runner
# ==============================================================================


async def main():
    parser = argparse.ArgumentParser(
        description="RAG Benchmark & Evaluation Runner (DeepEval + Gemini 3.6 Flash Judge)"
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Path to evaluation dataset directory",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default="hybrid",
        choices=["dense", "sparse", "hybrid", "mmr"],
        help="Retrieval strategy",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Hybrid retrieval alpha (dense weight)",
    )
    parser.add_argument(
        "--mmr-lambda", type=float, default=0.5, help="MMR diversity lambda"
    )
    parser.add_argument("--top-k", type=int, default=5, help="Top K chunks to return")
    parser.add_argument(
        "--fetch-k", type=int, default=20, help="Initial candidate pool size"
    )
    parser.add_argument(
        "--rerank", action="store_true", help="Enable Cross-Encoder Reranking"
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Evaluate retrieval only (zero LLM cost)",
    )
    parser.add_argument(
        "--compare-matrix",
        action="store_true",
        help="Benchmark all 5 standard retrieval configs",
    )
    parser.add_argument(
        "--eval-matrix-generation",
        action="store_true",
        help="Also run generation & DeepEval judging across the matrix (use --sample to limit time)",
    )
    parser.add_argument(
        "--eval-rag-triad",
        "--triad",
        action="store_true",
        help="Evaluate full RAG Triad: Context Relevancy, Context Precision, Answer Relevancy, Faithfulness, Correctness",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="all",
        choices=["all", "single", "multi", "no_answer"],
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Sample N questions per split (recommended for fast iteration)",
    )
    parser.add_argument(
        "--provider", type=str, default="gemini", choices=["gemini", "groq"]
    )
    parser.add_argument(
        "--generator-model",
        type=str,
        default="gemini-3.1-flash-lite",
        help="Generator LLM model",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default="gemini-3.1-flash-lite",
        help="DeepEval judge model",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=EVAL_DIR / "eval_report.md",
        help="Path to markdown report",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=EVAL_DIR / "eval_results.csv",
        help="Path to CSV details",
    )

    args = parser.parse_args()

    # Load Knowledge Base
    async with AsyncSessionLocal() as session:
        kb_query = await session.execute(
            select(KnowledgeBase).where(KnowledgeBase.name == KB_NAME)
        )
        kb_record = kb_query.scalars().first()
        if not kb_record:
            print(
                f"❌ Knowledge Base '{KB_NAME}' not found! Run 'eval/ingest.py' first."
            )
            sys.exit(1)
        kb = SimpleNamespace(
            id=str(kb_record.id),
            embedding_config=kb_record.embedding_config
            or {"model": "gemini-embedding-001"},
        )

    # Load Questions
    questions = load_eval_questions(
        args.dataset_dir, split=args.split, sample=args.sample
    )
    if not questions:
        print("❌ No questions found to evaluate!")
        sys.exit(1)

    print(
        f"🎯 Loaded {len(questions)} evaluation questions (split: '{args.split}', sample: {args.sample})"
    )

    # Determine whether generation runs
    run_gen = (not args.retrieval_only) and (
        args.eval_rag_triad or not args.compare_matrix or args.eval_matrix_generation
    )
    eval_triad = args.eval_rag_triad

    generator_provider = None
    judge_provider = None
    if run_gen:
        mode_label = (
            "Full RAG Triad + Correctness"
            if eval_triad
            else "Faithfulness + Correctness"
        )
        print(
            f"🤖 Initializing Generator ({args.provider}:{args.generator_model}) & DeepEval Judge ({args.judge_model}) [{mode_label}]"
        )
        generator_provider = provider_model_factory.create(
            {
                "generation": {
                    "provider": args.provider,
                    "llm_model": args.generator_model,
                    "temperature": 0.1,
                    "max_tokens": 800,
                }
            }
        )
        judge_provider = get_gemini_judge(model_name=args.judge_model)

    all_summaries = []
    all_raw_results = []

    if args.compare_matrix:
        print("\n" + "=" * 75)
        print("📊 RUNNING RETRIEVAL EXPERIMENT MATRIX (5 Configurations)")
        print(
            f"   ↳ Generation & DeepEval Judge: {'ENABLED' if run_gen else 'DISABLED (Retrieval Only)'}"
            f" (Triad: {'ENABLED' if eval_triad else 'DISABLED'})"
        )
        print("=" * 75)
        matrix = get_experiment_matrix()
        for label, ret_cfg, rerank_cfg in matrix:
            print(
                f"\n▶ Benchmarking: {label} (strategy={ret_cfg.strategy}, rerank={bool(rerank_cfg)})"
            )
            eval_out = await evaluate_single_config(
                kb=kb,
                questions=questions,
                retrieval_config=ret_cfg,
                rerank_config=rerank_cfg,
                run_generation=run_gen,
                eval_triad=eval_triad,
                generator_provider=generator_provider,
                judge_provider=judge_provider,
                label=label,
            )
            all_summaries.append(eval_out["summary"])
            all_raw_results.extend(eval_out["results"])
    else:
        ret_cfg = RetrievalConfig(
            strategy=args.strategy,
            alpha=args.alpha,
            mmr_lambda=args.mmr_lambda,
            top_k=args.top_k,
            fetch_k=args.fetch_k,
        )
        rerank_cfg = (
            RerankingConfig(
                enabled=True,
                model="cross-encoder/ms-marco-MiniLM-L-6-v2",
                top_n=args.top_k,
            )
            if args.rerank
            else None
        )
        label = f"{args.strategy.title()}" + (" + Rerank" if args.rerank else "")

        eval_out = await evaluate_single_config(
            kb=kb,
            questions=questions,
            retrieval_config=ret_cfg,
            rerank_config=rerank_cfg,
            run_generation=run_gen,
            eval_triad=eval_triad,
            generator_provider=generator_provider,
            judge_provider=judge_provider,
            label=label,
        )
        all_summaries.append(eval_out["summary"])
        all_raw_results.extend(eval_out["results"])

    # Output Console Summary Table
    print("\n" + "=" * 80)
    print("🏆 FINAL EVALUATION SCORECARD (DeepEval + Gemini 3.6 Flash Judge)")
    print("=" * 80)
    for s in all_summaries:
        print(
            f"📌 {s['label']:<24} | Hit@1: {s['hit@1']:>5.1f}% | Hit@3: {s['hit@3']:>5.1f}% | Hit@5: {s['hit@5']:>5.1f}% | MRR: {s['mrr']:>6.4f} | Latency: {s['avg_ret_latency_ms']:>5.1f}ms"
        )
        if s.get("run_generation"):
            triad_str = ""
            if s.get("eval_triad"):
                triad_str = (
                    f" | Ctx Rel: {s.get('context_relevancy', 0.0):>5.1f}%"
                    f" | Ctx Prec: {s.get('context_precision', 0.0):>5.1f}%"
                    f" | Ans Rel: {s.get('answer_relevancy', 0.0):>5.1f}%"
                )
            print(
                f"   ↳ Faithfulness: {s['faithfulness']:>5.1f}% | Correctness: {s['correctness']:>5.1f}% | Refusal: {s['refusal_rate']:>5.1f}%{triad_str}"
            )

    # Export Reports
    export_markdown_report(all_summaries, args.report)
    export_csv_results(all_raw_results, args.csv)
    print("=" * 80 + "\n")


if __name__ == "__main__":
    asyncio.run(main())
