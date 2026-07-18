from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class Modality(StrEnum):
    TEXT = "text"
    FIGURE = "figure"
    TABLE = "table"
    FORMULA = "formula"


class JobStatus(StrEnum):
    QUEUED = "queued"
    PARSING = "parsing"
    ENRICHING = "enriching"
    EXTRACTING = "extracting"
    MERGING = "merging"
    INDEXING = "indexing"
    READY = "ready"
    FAILED = "failed"


class EntityFact(BaseModel):
    name: str = Field(min_length=1, max_length=300)
    type: str = Field(default="concept", max_length=100)
    description: str = Field(default="", max_length=4000)


class RelationFact(BaseModel):
    source: str = Field(min_length=1, max_length=300)
    target: str = Field(min_length=1, max_length=300)
    description: str = Field(default="", max_length=4000)
    keywords: list[str] = Field(default_factory=list, max_length=20)
    weight: float = Field(default=1.0, ge=0.0, le=100.0)


class ExtractionResult(BaseModel):
    entities: list[EntityFact] = Field(default_factory=list, max_length=50)
    relations: list[RelationFact] = Field(default_factory=list, max_length=100)


class MultimodalChunk(BaseModel):
    id: str
    document_id: str
    ordinal: int
    modality: Modality
    content: str
    caption: str = ""
    section_path: str = ""
    page: int = 1
    bbox: tuple[float, float, float, float] | None = None
    asset_path: str | None = None
    content_hash: str


class Citation(BaseModel):
    chunk_id: str
    document_id: str
    title: str
    page: int
    modality: Modality
    quote: str
    bbox: tuple[float, float, float, float] | None = None
    asset_url: str | None = None
    score: float = 0.0


class QueryRequest(BaseModel):
    question: str = Field(min_length=2, max_length=4000)
    document_ids: list[str] = Field(default_factory=list)
    mode: Literal["naive", "local", "global", "hybrid", "mix"] = "mix"
    history: list[dict[str, str]] = Field(default_factory=list, max_length=20)


class QueryResponse(BaseModel):
    answer: str
    standalone_question: str
    citations: list[Citation]
    entities: list[dict[str, Any]] = Field(default_factory=list)
    relations: list[dict[str, Any]] = Field(default_factory=list)
    retrieved_chunks: list[dict[str, Any]] = Field(default_factory=list)
