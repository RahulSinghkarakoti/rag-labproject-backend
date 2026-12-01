# RAG Evaluation Benchmark Report (DeepEval + Gemini 3.6 Flash Judge)

**Dataset**: Enter The Gungeon Benchmark (`eval/dataset`)  
**Knowledge Base**: `Eval - Enter The Gungeon` | **Timestamp**: 2026-11-21 14:45:10  

## 1. Executive Summary & Configuration Comparison

| Configuration | Strategy | Rerank | Hit@1 (%) | Hit@5 (%) | MRR | Ctx Rel (%) | Ctx Prec (%) | Faith (%) | Ans Rel (%) | Corr (%) | Refusal (%) | Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hybrid + Rerank** | `hybrid` | ✓ | **50.0%** | 80.0% | **0.6033** | 29.6% | 49.0% | 70.0% | 96.7% | 45.0% | 100.0% | 4545.0 ms |

---
## 2. Key Metrics Explained (The RAG Triad + IR)
- **Hit@K**: Percentage of QA queries where the ground-truth document appeared in top $K$ candidates ($0.00 cost).
- **MRR (Mean Reciprocal Rank)**: Inverse rank score rewarding relevant documents ranking at top positions ($0.00 cost).
- **Context Relevancy (%) [Triad Leg 1]**: DeepEval metric evaluating the signal-to-noise ratio in retrieved context chunks.
- **Context Precision (%)**: DeepEval metric evaluating whether the highest quality context chunks are ranked at the top.
- **Faithfulness (%) [Triad Leg 2]**: DeepEval metric checking absence of hallucination against retrieved context.
- **Answer Relevancy (%) [Triad Leg 3]**: DeepEval metric checking if the generated answer directly addresses the query without topic drift.
- **Correctness (%)**: DeepEval G-Eval semantic and factual agreement with ground-truth reference answers.
- **Refusal Rate (%)**: DeepEval ProperRefusal metric verifying that unanswerable queries gracefully state lack of context.
