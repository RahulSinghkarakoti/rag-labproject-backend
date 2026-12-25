# RAG Lab - Backend Service

High-performance modular RAG (Retrieval-Augmented Generation) backend service built with FastAPI, PostgreSQL (`pgvector`), ARQ/Redis, LangChain, SentenceTransformers, and IBM Docling.

---

## 🚀 Key Features

- **Multi-Format Ingestion**: Supports `.pdf`, `.docx`, `.pptx`, `.xlsx`, `.txt`, `.md`, and `.csv`. Features local IBM Docling layout-aware parsing with TableFormer reconstruction and automatic fallback to fast `pypdf`.
- **Advanced Chunking Strategies**: Configurable via `ChunkerFactory`:
  - `structure_aware`: Hierarchical, layout-, heading-, and table-aware document splitting.
  - `recursive`: Standard recursive separator hierarchy.
  - `character`: Fixed separator character-based splitting.
  - `markdown`: Header-level Markdown structural splitting.
  - `semantic`: Embedding distance breakpoint splitting.
- **Hybrid Retrieval Subsystem**:
  - Dense cosine vector search via `pgvector`.
  - Sparse BM25 keyword search via PostgreSQL full-text search.
  - Weighted fusion ($\alpha$) combining dense and sparse candidate scores.
  - Maximal Marginal Relevance (MMR) for candidate diversity optimization.
  - Multi-Knowledge-Base querying grouped by embedding model.
- **Cross-Encoder Reranking**: High-precision semantic scoring against anchor queries (`BAAI/bge-reranker-base`, `BAAI/bge-reranker-large`, `ms-marco-MiniLM-L-6-v2`).
- **Query Transformation**:
  - `rewrite`: Conversational question decontextualization.
  - `hyde`: Hypothetical Document Embeddings.
  - `multi_query`: Semantic sub-aspect expansions.
  - `step_back`: High-level concept abstraction.
  - `sub_queries`: Complex question decomposition.
- **Progressive Memory Management**: Sliding-window context with automated rolling background conversation summarization.
- **Observability & Streaming**:
  - Real-time Server-Sent Events (SSE) for both ingestion progress and token generation.
  - Client disconnect monitoring with atomic cancellation rollback.
  - Fine-grained audit trail persisting `Run`, `RunStep`, and `ModelCall` records.

---

## 🏗 System Architecture & Detailed Flows

Complete architectural diagrams and step-by-step pipeline flows are documented in the [`flow/`](flow/README.md) directory:

- 📥 [**Document Ingestion Pipeline**](flow/ingestion_pipeline.md): Upload, file detection, Docling parsing, chunking, vector embedding, and pgvector persistence.
- 🔍 [**Query Execution Pipeline**](flow/query_pipeline.md): Query orchestration, memory compaction, reranking, SSE streaming, and cancellation handling.
- 🔎 [**Retrieval Workflow Pipeline**](flow/retrieval_pipeline.md): Dense, sparse BM25, hybrid weighted fusion ($\alpha$), and MMR.
- 🔄 [**Query Transformation Pipeline**](flow/query_transformation_pipeline.md): Rewriter, HyDE, multi-query, step-back, and sub-queries.

---

## 🛠 Tech Stack

- **Framework**: FastAPI, Uvicorn, Pydantic v2
- **Database & Storage**: PostgreSQL with `pgvector`, SQLAlchemy 2.0 (asyncio), Alembic
- **Queue & Real-time**: Redis, ARQ, Server-Sent Events (SSE)
- **Document Processing**: IBM Docling, PyPDF
- **Embeddings & Reranking**: SentenceTransformers (`all-MiniLM-L6-v2`, `BAAI/bge-large-en-v1.5`), Cross-Encoders
- **LLM Providers**: Groq, Google Gemini, OpenAI

---

## 📂 Project Structure

```text
backend/
├── app/
│   ├── api/             # FastAPI route controllers (auth, documents, kbs, threads, runs)
│   ├── core/            # Configuration, database, Redis, security, SSE, cancellation
│   ├── database/        # Async SQLAlchemy engine and session setup
│   ├── models/          # SQLAlchemy ORM models (User, Project, KB, Document, Thread, Run, etc.)
│   ├── rag/             # Core RAG subsystem:
│   │   ├── chunking/    # Splitters & structure-aware chunking
│   │   ├── embeddings/  # SentenceTransformer vector embeddings
│   │   ├── generation/  # LLM provider integration (Gemini, Groq, OpenAI)
│   │   ├── loaders/     # Multi-format document loaders & Docling engine
│   │   ├── memory/      # Progressive summarizer & context builder
│   │   ├── pipeline/    # Ingestion & query pipeline orchestrators
│   │   ├── query/       # Query transformation strategies
│   │   ├── reranking/   # Cross-encoder rerankers
│   │   └── vectorstore/ # pgvector vector store implementation
│   ├── schemas/         # Pydantic request/response schemas
│   ├── services/        # Business logic services
│   └── workers/         # ARQ background ingestion workers
├── flow/                # Architecture diagrams and technical pipeline documentation
├── migrations/          # Alembic database migrations
├── tests/               # Pytest automated test suites
├── worker.py            # ARQ background worker entrypoint
└── pyproject.toml       # Project dependencies & metadata (uv)
```

---

## 🚦 Getting Started

### 1. Prerequisites
- Python 3.12+
- PostgreSQL with `pgvector` extension enabled
- Redis 6.0+
- [`uv`](https://github.com/astral-sh/uv) (recommended package manager)

### 2. Environment Setup

Copy `.env.example` to `.env` and fill in credentials:
```bash
cp .env.example .env
```

### 3. Install Dependencies
```bash
uv sync
```

### 4. Run Database Migrations
```bash
uv run alembic upgrade head
```

### 5. Start the Services

**Start the FastAPI Web Server:**
```bash
uv run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

**Start the ARQ Background Ingestion Worker:**
```bash
uv run arq worker.WorkerSettings
```

---

## 🧪 Running Tests & Quality Checks

Run test suite:
```bash
uv run pytest
```

Run code formatting and linting:
```bash
uv run ruff check .
```
