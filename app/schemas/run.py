from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class RunStepResponse(BaseModel):
    id: UUID
    run_id: UUID
    parent_step_id: UUID | None = None
    step_type: str
    sequence: int
    status: str
    input: Any | None = None
    output: Any | None = None
    config: Any | None = None
    error: Any | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict, validation_alias="metadata_")

    model_config = ConfigDict(from_attributes=True)


class ModelCallResponse(BaseModel):
    id: UUID
    run_id: UUID
    provider: str
    model: str
    request: dict[str, Any] | None = None
    response: dict[str, Any] | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    latency_ms: int | None = None
    status: str = "completed"
    error: dict[str, Any] | None = None

    model_config = ConfigDict(from_attributes=True)


class RetrievalResultResponse(BaseModel):
    id: UUID
    chunk_id: UUID
    rank: int | None = None
    score: float | None = None
    rerank_score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict, validation_alias="metadata_")

    model_config = ConfigDict(from_attributes=True)


class RetrievalRunResponse(BaseModel):
    id: UUID
    run_id: UUID
    query: str
    retriever_type: str
    top_k: int | None = None
    results: list[RetrievalResultResponse] = Field(default_factory=list)

    model_config = ConfigDict(from_attributes=True)


class RunDetailsResponse(BaseModel):
    id: UUID
    thread_id: UUID
    input_message_id: UUID | None = None
    output_message_id: UUID | None = None
    run_type: str
    status: str
    started_at: datetime | None = None
    completed_at: datetime | None = None
    error: Any | None = None
    steps: list[RunStepResponse] = Field(default_factory=list)
    model_calls: list[ModelCallResponse] = Field(default_factory=list)
    retrieval_runs: list[RetrievalRunResponse] = Field(default_factory=list)

    model_config = ConfigDict(from_attributes=True)
