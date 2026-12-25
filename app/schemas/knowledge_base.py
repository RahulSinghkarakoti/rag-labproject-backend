from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.core.model_config import DEFAULT_EMBEDDING_MODEL, validate_embedding_model


class ChunkingConfig(BaseModel):
    parser_engine: Literal["auto", "docling", "fast"] = "auto"
    strategy: Literal["structure_aware", "recursive", "markdown", "semantic", "character"] = "structure_aware"
    chunk_size: int = Field(default=1000, ge=100, le=4000)
    chunk_overlap: int = Field(default=200, ge=0, le=1000)

    @model_validator(mode="after")
    def validate_overlap(self) -> "ChunkingConfig":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self

class EmbeddingConfig(BaseModel):
    model: str = DEFAULT_EMBEDDING_MODEL
    _validate_model = field_validator("model")(validate_embedding_model)



# class IndexingConfig(BaseModel):
#     retriever: Literal["similarity", "mmr", "similarity-score-threshold"] = "similarity"
#     top_k: int = Field(default=5, ge=1, le=20)
#     similarity_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
#     reranking: bool = True
#     citations: bool = True


class KnowledgeBaseCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    description: str | None = None
    chunking_config: ChunkingConfig | None = None
    embedding_config: EmbeddingConfig | None = None
    # indexing_config: Optional[IndexingConfig] = None


class KnowledgeBaseUpdateRequest(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=255)
    description: str | None = None
    chunking_config: ChunkingConfig | None = None
    embedding_config: EmbeddingConfig | None = None
    reindex_documents: bool = False
    # indexing_config: Optional[IndexingConfig] = None


class KnowledgeBaseResponse(BaseModel):
    id: UUID
    project_id: UUID
    name: str
    description: str | None = None
    chunking_config: dict[str, Any] = Field(default_factory=dict)
    embedding_config: dict[str, Any] = Field(default_factory=dict)
    indexing_config: dict[str, Any] = Field(default_factory=dict)
    document_count: int | None = 0
    created_at: datetime | None = None
    updated_at: datetime | None = None

    model_config = ConfigDict(from_attributes=True)


class KnowledgeBaseStatsResponse(BaseModel):
    knowledge_base_id: UUID
    total_documents: int = 0
    total_chunks: int = 0
    total_tokens: int = 0
    storage_size_bytes: int = 0
    status_counts: dict[str, int] = Field(default_factory=dict)
