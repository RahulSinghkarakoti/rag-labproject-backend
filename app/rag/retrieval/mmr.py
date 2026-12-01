from typing import Any
import numpy as np


def maximal_marginal_relevance(
    query_embedding: list[float],
    results: list[tuple[Any, float]],
    *,
    top_k: int,
    lambda_mult: float,
) -> list[Any]:
    """
    Maximal Marginal Relevance (MMR) for diverse search candidate selection.
    Uses NumPy matrix operations for fast, vectorized cosine similarity computation.
    """
    if not results or top_k <= 0:
        return []

    candidates = list(results)
    doc_embeddings = np.array([doc.embedding for doc, _ in candidates], dtype=np.float32)
    relevances = np.array([rel for _, rel in candidates], dtype=np.float32)

    # Compute L2 norms
    norms = np.linalg.norm(doc_embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normed_embeddings = doc_embeddings / norms

    # Pre-compute pairwise cosine similarity matrix between all candidates: shape (N, N)
    sim_matrix = np.dot(normed_embeddings, normed_embeddings.T)

    selected_indices: list[int] = []
    unselected = list(range(len(candidates)))

    while unselected and len(selected_indices) < top_k:
        if not selected_indices:
            # First item: pick the candidate with highest relevance
            best_idx = int(np.argmax(relevances))
        else:
            # Vectorized diversity: max similarity of each candidate to any already selected candidate
            chosen_sub_sim = sim_matrix[unselected][:, selected_indices]
            max_diversity = np.max(chosen_sub_sim, axis=1)

            mmr_scores = lambda_mult * relevances[unselected] - (1.0 - lambda_mult) * max_diversity
            best_unselected_idx = int(np.argmax(mmr_scores))
            best_idx = unselected[best_unselected_idx]

        selected_indices.append(best_idx)
        unselected.remove(best_idx)

    selected_docs = []
    for idx in selected_indices:
        doc, rel = candidates[idx]
        doc.score = float(rel)
        selected_docs.append(doc)

    return selected_docs
