from __future__ import annotations

import asyncio
import shutil
import uuid
from pathlib import Path

from .config import Settings
from .db import SQLiteStore
from .embeddings import Embedder
from .llm import LLM
from .models import ExtractionResult, JobStatus, MultimodalChunk
from .parser import PaperParser
from .stores import GraphStore, VectorStore, normalize_entity

EXTRACTION_PROMPT = """Extract a concise knowledge graph from this research-paper chunk.
Return only entities that matter to the scientific content. Relations must reference entity names
present in the entity list. Preserve model, dataset, metric, method, task and mathematical concept
names. Descriptions must be grounded in this chunk.

Section: {section}
Modality: {modality}
Content:
{content}
"""


def point_id(value: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"paper-lightrag:vector:{value}"))


class IndexingPipeline:
    def __init__(
        self,
        settings: Settings,
        db: SQLiteStore,
        llm: LLM,
        embedder: Embedder,
        graph: GraphStore,
        vectors: VectorStore,
    ):
        self.settings = settings
        self.db = db
        self.llm = llm
        self.embedder = embedder
        self.graph = graph
        self.vectors = vectors
        self.parser = PaperParser(settings, llm, embedder)

    async def run(self, job_id: str, document_id: str) -> None:
        document = self.db.get_document(document_id)
        if not document:
            raise KeyError(document_id)
        try:
            self.db.update_job(job_id, JobStatus.PARSING, 0.05)
            chunks = await self.parser.parse(document_id, Path(document["file_path"]))
            self.db.save_chunks(chunks)

            self.db.update_job(job_id, JobStatus.EXTRACTING, 0.25)
            extractions: list[ExtractionResult] = []
            for index, chunk in enumerate(chunks):
                cached = self.db.get_extraction(chunk.id)
                if cached:
                    extraction = ExtractionResult.model_validate(cached)
                else:
                    prompt = EXTRACTION_PROMPT.format(
                        section=chunk.section_path,
                        modality=chunk.modality,
                        content=chunk.content[:12000],
                    )
                    extraction = await self.llm.structured(prompt, ExtractionResult, role="extract")
                    self.db.save_extraction(chunk.id, extraction.model_dump())
                extractions.append(extraction)
                self.db.update_job(
                    job_id, JobStatus.EXTRACTING, 0.25 + 0.35 * (index + 1) / len(chunks)
                )

            self.db.update_job(job_id, JobStatus.MERGING, 0.62)
            await asyncio.to_thread(
                self.graph.upsert_document, document_id, document["title"], chunks
            )
            for chunk, extraction in zip(chunks, extractions, strict=True):
                await asyncio.to_thread(self.graph.merge_extraction, chunk, extraction)

            self.db.update_job(job_id, JobStatus.INDEXING, 0.78)
            await asyncio.to_thread(self._index_vectors, chunks, extractions)
            self.db.update_job(job_id, JobStatus.READY, 1.0)
        except Exception as exc:
            self.db.update_job(job_id, JobStatus.FAILED, 0.0, str(exc)[:4000])
            raise

    def _index_vectors(
        self, chunks: list[MultimodalChunk], extractions: list[ExtractionResult]
    ) -> None:
        self.vectors.ensure_collections(self.embedder.dimension)
        chunk_rows = []
        chunk_texts = []
        entity_rows: dict[str, dict] = {}
        entity_texts: dict[str, str] = {}
        relation_rows = []
        relation_texts = []
        for chunk, extraction in zip(chunks, extractions, strict=True):
            text = f"{chunk.section_path}\n{chunk.content}".strip()
            chunk_rows.append(
                {
                    "point_id": point_id(chunk.id),
                    "payload": {
                        "workspace_id": self.settings.workspace_id,
                        "document_id": chunk.document_id,
                        "modality": str(chunk.modality),
                        "neo4j_id": chunk.id,
                        "chunk_id": chunk.id,
                        "content_hash": chunk.content_hash,
                    },
                }
            )
            chunk_texts.append(text)
            for entity in extraction.entities:
                normalized = normalize_entity(entity.name)
                key = f"{self.settings.workspace_id}:{normalized}"
                vector_key = f"{key}:{chunk.document_id}"
                entity_rows[vector_key] = {
                    "point_id": point_id(vector_key),
                    "payload": {
                        "workspace_id": self.settings.workspace_id,
                        "document_id": chunk.document_id,
                        "modality": "text",
                        "neo4j_id": key,
                        "entity_name": entity.name,
                        "content_hash": chunk.content_hash,
                    },
                }
                entity_texts[vector_key] = (
                    f"{entity.name}. Type: {entity.type}. {entity.description}"
                )
            for index, relation in enumerate(extraction.relations):
                relation_id = f"{chunk.id}:r{index}"
                relation_rows.append(
                    {
                        "point_id": point_id(relation_id),
                        "payload": {
                            "workspace_id": self.settings.workspace_id,
                            "document_id": chunk.document_id,
                            "modality": str(chunk.modality),
                            "neo4j_id": relation_id,
                            "relation_id": relation_id,
                            "content_hash": chunk.content_hash,
                        },
                    }
                )
                relation_texts.append(
                    f"{relation.source} -> {relation.target}. {' '.join(relation.keywords)}. "
                    f"{relation.description}"
                )
        self.vectors.upsert("chunks", chunk_rows, self.embedder.encode(chunk_texts))
        values = list(entity_rows)
        self.vectors.upsert(
            "entities",
            [entity_rows[key] for key in values],
            self.embedder.encode([entity_texts[key] for key in values]),
        )
        self.vectors.upsert("relations", relation_rows, self.embedder.encode(relation_texts))

    async def delete_document(self, document_id: str) -> None:
        document = self.db.get_document(document_id)
        if not document:
            raise KeyError(document_id)
        chunks = self.db.list_chunks(document_id)
        await asyncio.to_thread(self.graph.delete_document, document_id)
        await asyncio.to_thread(self.vectors.delete_document, document_id)
        for chunk in chunks:
            asset = chunk.get("asset_path")
            if asset:
                Path(asset).unlink(missing_ok=True)
        asset_dir = self.settings.data_dir / "assets" / document_id
        if asset_dir.exists():
            shutil.rmtree(asset_dir)
        Path(document["file_path"]).unlink(missing_ok=True)
        self.db.delete_document(document_id)
