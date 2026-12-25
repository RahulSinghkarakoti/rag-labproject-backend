import asyncio
from collections import defaultdict

from app.core.model_config import DEFAULT_EMBEDDING_MODEL
from app.rag.embeddings import GeminiEmbedder
from app.rag.retrieval.dense import retrieve_dense
from app.rag.retrieval.fusion import weighted_fusion
from app.rag.retrieval.mmr import maximal_marginal_relevance
from app.rag.retrieval.sparse import retrieve_sparse


class RetrievalWorkflow:
    """Coordinate dense, sparse, hybrid, and MMR retrieval for knowledge bases."""

    def __init__(self, vector_store):
        self.vector_store = vector_store



    async def retrieve(self, queries: list[str], knowledge_bases: list, config):
        """Retrieve relevant documents using dense, sparse, hybrid, or MMR."""
        if not queries or not knowledge_bases:
            return []

        # 1. Group Knowledge Bases by embedding model
        by_model = defaultdict(list)
        for kb in knowledge_bases:
            embedding_config = kb.embedding_config or {}
            model = embedding_config.get("model") or config.dense_model or DEFAULT_EMBEDDING_MODEL
            by_model[model].append(str(kb.id))
        strategy = config.strategy
        documents = []
        def deduplicate_scored(results):
            """Keep the highest-scoring occurrence of each document."""
            unique = {}
            for document, score in results:
                doc_id = str(document.id)
                if doc_id not in unique or score > unique[doc_id][1]:
                    unique[doc_id] = (document, score)
            return list(unique.values())
        for model, knowledge_base_ids in by_model.items():
            embedder = GeminiEmbedder(model_name=model)
            filters = {"knowledge_base_id": knowledge_base_ids}
            # Gather candidates across ALL queries before selecting final results.
            all_dense = []
            all_sparse = []

            # Batch compute embeddings upfront across queries in a single forward pass
            query_embeddings: dict[str, list[float]] = {}
            if strategy in {"dense", "hybrid", "mmr"}:
                if len(queries) == 1:
                    query_embeddings[queries[0]] = await asyncio.to_thread(
                        embedder.embed_query, queries[0]
                    )
                else:
                    embeddings = await asyncio.to_thread(
                        embedder.embed_documents, queries
                    )
                    query_embeddings = dict(zip(queries, embeddings, strict=False))

            async def process_query(query, emb=embedder, flt=filters):
                res_dense = []
                res_sparse = []
                # 2. Dense retrieval
                candidate_fetch_k = (
                    config.fetch_k
                    if (strategy == "mmr" or config.fetch_k > config.top_k)
                    else config.top_k
                )
                if strategy in {"dense", "hybrid", "mmr"}:
                    dense_results = await retrieve_dense(
                        self.vector_store,
                        emb,
                        query,
                        top_k=candidate_fetch_k,
                        filters=flt,
                        query_embedding=query_embeddings.get(query),
                    )

                    if config.similarity_threshold is not None:
                        dense_results = [
                            (doc, score)
                            for doc, score in dense_results
                            if score >= config.similarity_threshold
                        ]

                    res_dense.extend(dense_results)
                # 3. Sparse retrieval
                if strategy in {"sparse", "hybrid"}:
                    sparse_results = await retrieve_sparse(
                        self.vector_store,
                        query,
                        model=config.sparse_model,
                        top_k=candidate_fetch_k,
                        filters=flt,
                    )
                    res_sparse.extend(sparse_results)
                return res_dense, res_sparse

            results = await asyncio.gather(*[process_query(q) for q in queries])
            for res_dense, res_sparse in results:
                all_dense.extend(res_dense)
                all_sparse.extend(res_sparse)
            # 4. Deduplicate candidates across queries
            all_dense = deduplicate_scored(all_dense)
            all_sparse = deduplicate_scored(all_sparse)

            # 5. Apply the selected strategy globally across these queries
            if strategy == "dense":
                selected = []
                for doc, score in sorted(
                    all_dense,
                    key=lambda item: item[1],
                    reverse=True,
                )[:config.top_k]:
                    doc.score = float(score)
                    selected.append(doc)
            elif strategy == "sparse":
                selected = []
                for doc, score in sorted(
                    all_sparse,
                    key=lambda item: item[1],
                    reverse=True,
                )[:config.top_k]:
                    doc.score = float(score)
                    selected.append(doc)
            elif strategy == "hybrid":
                selected = weighted_fusion(
                    all_dense,
                    all_sparse,
                    alpha=config.alpha,
                    top_k=config.top_k,
                )
            elif strategy == "mmr":
                if not all_dense:
                    selected = []
                else:
                    # A single MMR pass over candidates from every query.
                    combined_query = " ".join(queries)
                    query_embedding = await asyncio.to_thread(embedder.embed_query, combined_query)
                    selected = maximal_marginal_relevance(
                        query_embedding,
                        all_dense,
                        top_k=config.top_k,
                        lambda_mult=config.mmr_lambda,
                    )

            else:
                raise ValueError(f"Unsupported retrieval strategy: {strategy}")
            documents.extend(selected)
        # 6. Final deduplication and global limit
        unique = {}
        for document in documents:
            unique.setdefault(str(document.id), document)
        final_documents = list(unique.values())[:config.top_k]

        return final_documents
