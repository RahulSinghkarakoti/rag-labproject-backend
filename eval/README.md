# RAG Evaluation Guide & Command Reference

This guide documents the evaluation framework for the RAG platform. The evaluation suite is powered by **DeepEval** with **Google Gemini 3.6 Flash** as the LLM judge, decoupled into deterministic zero-cost retrieval benchmarks and concurrent generation/RAG Triad scoring.

---

## 1. Directory Structure

All evaluation scripts, dataset files, judges, metrics, and generated reports reside in [`eval/`](file:///home/rahulkarakoti/Documents/NOTEBOOKLLM-LITE/backend/eval):

```text
eval/
├── dataset/
│   ├── documents.csv                         # 20 Enter the Gungeon wiki articles (knowledge corpus)
│   ├── single_passage_answer_questions.csv   # 40 single-hop questions with ground-truth answers
│   ├── multi_passage_answer_questions.csv    # 40 multi-hop synthesis questions with ground-truth answers
│   └── no_answer_questions.csv               # 40 unanswerable questions (hallucination refusal test)
├── judges/
│   ├── __init__.py
│   └── gemini_judge.py                       # DeepEval custom GeminiFlashJudge wrapper (gemini-3.6-flash)
├── metrics/
│   ├── __init__.py
│   └── geval_metrics.py                      # DeepEval RAG Triad metrics (Context Relevancy, Precision, Faithfulness, Answer Relevancy, G-Eval)
├── ingest.py                                 # Corpus ingestion into PostgreSQL / PgVector
├── run_eval.py                               # Evaluation CLI harness & benchmark runner
├── eval_report.md                            # Generated markdown scorecard
├── eval_results.csv                          # Detailed per-query results CSV
└── README.md                                 # This documentation file
```

Total dataset: **120 test cases** across 20 source documents.

---

## 2. Ingestion & Database Setup

Before running evaluation benchmarks, the benchmark corpus must be chunked and indexed into PostgreSQL/PgVector under the dedicated knowledge base **`Eval - Enter The Gungeon`**.

### Verify or Ingest Dataset:
```bash
uv run python eval/ingest.py
```
- If the knowledge base already contains all 20 documents, ingestion is skipped automatically.

### Force Re-index (Wipe & Re-embed Chunks):
```bash
uv run python eval/ingest.py --reindex
```

---

## 3. Evaluation Architecture: The RAG Triad + IR Metrics

The evaluation suite evaluates both traditional Information Retrieval (IR) metrics and the complete **RAG Triad**:

```mermaid
flowchart TD
    Q["User Query (Input)"]
    C["Retrieved Chunks (Context)"]
    A["Generated Answer (Output)"]
    GT["Ground Truth (Expected Output)"]

    Q <-->|"1. Context Relevancy & Precision (Leg 1)"| C
    C <-->|"2. Groundedness / Faithfulness (Leg 2)"| A
    Q <-->|"3. Answer Relevancy (Leg 3)"| A
    A <-->|"4. Semantic Correctness"| GT

    style Q fill:#e1f5fe,stroke:#0288d1,stroke-width:2px
    style C fill:#fff3e0,stroke:#f57c00,stroke-width:2px
    style A fill:#e8f5e9,stroke:#388e3c,stroke-width:2px
    style GT fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px
```

### Decoupled Two-Tier Evaluation Design:

1. **Tier 1: Deterministic Retrieval Evaluation ($0.00 / Zero LLM Cost)**
   - Computes **Hit@1**, **Hit@3**, **Hit@5**, **MRR (Mean Reciprocal Rank)**, and retrieval latency directly in memory against vector embeddings and BM25 index.
   - Evaluates whether target documents appear in candidates without consuming LLM API calls.

2. **Tier 2: Generation & The Complete RAG Triad (DeepEval + Gemini 3.6 Flash Judge)**
   - **Leg 1 (Query $\leftrightarrow$ Context)**:
     - **Contextual Relevancy**: Evaluates chunk signal-to-noise ratio (detects context stuffing/irrelevant noise).
     - **Contextual Precision**: Evaluates ranking quality (validates whether Stage-2 Cross-Encoder rerankers push the best chunk to Rank 1).
   - **Leg 2 (Context $\leftrightarrow$ Answer)**:
     - **Faithfulness**: Verifies whether all claims are grounded in retrieved passages (penalizes hallucinations).
   - **Leg 3 (Query $\leftrightarrow$ Answer)**:
     - **Answer Relevancy**: Verifies that the answer directly addresses the user's prompt without topic drift or evasiveness.
   - **Ground-Truth & Negative Constraints**:
     - **Correctness (G-Eval)**: Factual and semantic agreement with benchmark reference answers.
     - **Proper Refusal (G-Eval)**: Evaluated on `no_answer_questions.csv` to ensure the system gracefully declines when context lacks facts.

---

## 4. Run Commands & Recipes

The evaluation harness is executed via:
```bash
uv run python eval/run_eval.py [OPTIONS]
```

### Recipe 1: Fast 5-Way Retrieval Matrix ($0 LLM Cost)
Compare Pure Dense, Pure BM25, Hybrid, Hybrid + Cross-Encoder, and MMR across all 120 questions in ~20 seconds:
```bash
uv run python eval/run_eval.py --compare-matrix
```
*Note: Generation and LLM judging are skipped in this mode. LLM metric columns will display `N/A`.*

---

### Recipe 2: Full RAG Triad Evaluation (`--eval-rag-triad` or `--triad`)
Evaluate all retrieval metrics **plus the full RAG Triad** (Context Relevancy, Context Precision, Faithfulness, Answer Relevancy, Correctness, and Refusal):
```bash
# Recommended baseline: Hybrid search with a 3-question sample per split (9 questions total)
uv run python eval/run_eval.py --strategy hybrid --eval-rag-triad --sample 3
```

---

### Recipe 3: Complete Experiment Matrix with Full Triad Evaluation
Run all 5 retrieval configurations through Generation & the full RAG Triad:
```bash
# Sample 2 questions per split across all 5 configurations
uv run python eval/run_eval.py --compare-matrix --eval-rag-triad --sample 2
```
*Tip: Populates every column in the scorecard across all 5 retrieval strategies.*

---

### Recipe 4: Single Strategy Benchmarks

#### Default Hybrid Run:
```bash
uv run python eval/run_eval.py --strategy hybrid --alpha 0.5 --eval-rag-triad --sample 5
```

#### Pure Dense Search:
```bash
uv run python eval/run_eval.py --strategy dense --eval-rag-triad --sample 5
```

#### Pure Sparse (BM25 Keyword Search):
```bash
uv run python eval/run_eval.py --strategy sparse --eval-rag-triad --sample 5
```

#### MMR (Maximal Marginal Relevance Diversity):
```bash
uv run python eval/run_eval.py --strategy mmr --mmr-lambda 0.6 --eval-rag-triad --sample 5
```

#### Hybrid + Stage-2 Cross-Encoder Reranking:
```bash
uv run python eval/run_eval.py --strategy hybrid --rerank --eval-rag-triad --sample 5
```

---

### Recipe 5: Tuning Hybrid Alpha ($\alpha$)
The `--alpha` parameter balances dense semantic similarity vs. sparse keyword matching:
- `--alpha 1.0`: 100% Dense, 0% BM25
- `--alpha 0.0`: 0% Dense, 100% BM25
- `--alpha 0.5`: 50/50 Balanced (Default)

```bash
# Keyword-weighted hybrid (best for exact entity names and technical IDs):
uv run python eval/run_eval.py --strategy hybrid --alpha 0.3 --eval-rag-triad --sample 3

# Semantic-weighted hybrid (best for conceptual inquiries):
uv run python eval/run_eval.py --strategy hybrid --alpha 0.7 --eval-rag-triad --sample 3
```

---

### Recipe 6: Targeted Hallucination & Refusal Testing (`--split no_answer`)
Isolate unanswerable queries to measure hallucination resistance:
```bash
uv run python eval/run_eval.py --strategy hybrid --split no_answer --eval-rag-triad --sample 5
```

---

### Recipe 7: Specifying Generator and Judge Models
Specify custom models or providers:
```bash
uv run python eval/run_eval.py \
  --provider gemini \
  --generator-model gemini-3.6-flash \
  --judge-model gemini-3.6-flash \
  --eval-rag-triad \
  --sample 3
```

---

## 5. Complete CLI Options Cheat-Sheet

| Option | Type | Default | Description |
| :--- | :---: | :---: | :--- |
| `--compare-matrix` | flag | `False` | Benchmarks all 5 retrieval configurations side-by-side ($0 LLM cost). |
| `--eval-rag-triad`, `--triad` | flag | `False` | Enables full RAG Triad evaluation: Context Relevancy, Context Precision, Answer Relevancy, Faithfulness, Correctness. |
| `--eval-matrix-generation` | flag | `False` | Enables generation and judging for all matrix configs (use `--sample` to limit time/cost). |
| `--strategy` | choice | `hybrid` | Retrieval strategy: `dense`, `sparse`, `hybrid`, `mmr`. |
| `--alpha` | float | `0.5` | Dense weight for hybrid search (`0.0` = pure BM25, `1.0` = pure dense). |
| `--mmr-lambda` | float | `0.5` | Diversity trade-off for MMR (`1.0` = max relevance, `0.0` = max diversity). |
| `--rerank` | flag | `False` | Enables Stage-2 Cross-Encoder reranking (`ms-marco-MiniLM-L-6-v2`). |
| `--top-k` | int | `5` | Number of context chunks retrieved and passed to the generator. |
| `--fetch-k` | int | `20` | Candidate pool size retrieved prior to fusion/reranking. |
| `--retrieval-only` | flag | `False` | Disables LLM generation and judging; only evaluates retrieval metrics. |
| `--sample` | int | `None` | Evaluates only the first N questions per split (recommended for fast iteration). |
| `--split` | choice | `all` | Evaluates a specific split: `all`, `single`, `multi`, `no_answer`. |
| `--provider` | choice | `gemini` | LLM generation provider: `gemini`, `groq`. |
| `--generator-model` | str | `gemini-3.6-flash` | LLM model identifier for response generation. |
| `--judge-model` | str | `gemini-3.6-flash` | DeepEval LLM judge model identifier. |
| `--report` | path | `eval/eval_report.md` | Path to export the Markdown scorecard. |
| `--csv` | path | `eval/eval_results.csv` | Path to export per-query details CSV. |

---

## 6. Metric Definitions & Diagnostic Meaning

Generated results are displayed on the console and written to [`eval/eval_report.md`](file:///home/rahulkarakoti/Documents/NOTEBOOKLLM-LITE/backend/eval/eval_report.md) and [`eval/eval_results.csv`](file:///home/rahulkarakoti/Documents/NOTEBOOKLLM-LITE/backend/eval/eval_results.csv):

| Metric | Category | Range | Diagnostic Meaning |
| :--- | :---: | :---: | :--- |
| **Hit@1 / Hit@3 / Hit@5** | IR Retrieval | `0.0% – 100.0%` | Did the target source document appear in top candidates? |
| **MRR** | IR Retrieval | `0.0 – 1.0` | Inverse rank ($\frac{1}{\text{rank}}$). Score is 1.0 if correct document is Rank 1. |
| **Avg Latency (ms)** | IR Retrieval | `ms` | Average millisecond retrieval time per query. |
| **Context Relevancy** | RAG Triad Leg 1 | `0.0% – 100.0%` | Proportion of retrieved sentences relevant to query. **Low score** = context stuffing / chunk noise. |
| **Context Precision** | Ranking Quality | `0.0% – 100.0%` | Whether relevant chunks are ranked at the top. **Low score** = poor ranking; reranker required. |
| **Faithfulness** | RAG Triad Leg 2 | `0.0% – 100.0%` | Factual grounding in context. **Low score** = hallucination / ungrounded claims. |
| **Answer Relevancy** | RAG Triad Leg 3 | `0.0% – 100.0%` | Directness in addressing prompt. **Low score** = conversational fluff / topic drift. |
| **Correctness** | Ground-Truth QA | `0.0% – 100.0%` | Factual agreement with benchmark reference answer. |
| **Refusal Rate** | Negative Constraint | `0.0% – 100.0%` | Evaluated on unanswerable queries. Score is 100% if system declines, 0% if it fabricates facts. |
