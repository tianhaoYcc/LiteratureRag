from __future__ import annotations

import asyncio
import json
from typing import Any

from pydantic import BaseModel, Field

from .config import Settings
from .db import SQLiteStore
from .embeddings import Embedder
from .llm import LLM
from .models import Citation, Modality, QueryRequest, QueryResponse
from .stores import GraphStore, VectorStore


class QueryPlan(BaseModel):
    standalone_question: str
    low_level: list[str] = Field(default_factory=list, max_length=12)
    high_level: list[str] = Field(default_factory=list, max_length=12)


PLAN_PROMPT = """Rewrite the final question as a standalone English question.
Identify retrieval keys. low_level contains concrete entity, model, dataset, and metric names.
high_level contains themes or relation concepts.
Conversation history:
{history}
Question: {question}
"""


class Retriever:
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

    async def query(self, request: QueryRequest) -> QueryResponse:
        plan = await self.llm.structured(
            PLAN_PROMPT.format(
                history=json.dumps(request.history, ensure_ascii=False), question=request.question
            ),
            QueryPlan,
            role="extract",
        )
        question = plan.standalone_question or request.question
        vector = (await asyncio.to_thread(self.embedder.encode, [question]))[0]
        mode = request.mode
        naive_hits: list[dict[str, Any]] = []
        local_data: dict[str, list[Any]] = {
            "entities": [],
            "relations": [],
            "chunk_ids": [],
        }
        global_data: dict[str, list[Any]] = {
            "entities": [],
            "relations": [],
            "chunk_ids": [],
        }

        if mode in {"naive", "mix"}:
            naive_hits = await asyncio.to_thread(
                self.vectors.search, "chunks", vector, 20, request.document_ids
            )
        if mode in {"local", "hybrid", "mix"}:
            entity_hits = await asyncio.to_thread(
                self.vectors.search, "entities", vector, 15, request.document_ids
            )
            entity_names = list(plan.low_level)
            entity_names.extend(
                hit.get("entity_name", "") for hit in entity_hits if hit.get("entity_name")
            )
            local_data = await asyncio.to_thread(
                self.graph.local_context,
                list(dict.fromkeys(entity_names))[:20],
                request.document_ids,
            )
        if mode in {"global", "hybrid", "mix"}:
            relation_hits = await asyncio.to_thread(
                self.vectors.search, "relations", vector, 15, request.document_ids
            )
            global_data = await asyncio.to_thread(
                self.graph.global_context,
                [hit["relation_id"] for hit in relation_hits if hit.get("relation_id")],
                request.document_ids,
            )

        scores: dict[str, float] = {}
        for hit in naive_hits:
            scores[hit["chunk_id"]] = max(scores.get(hit["chunk_id"], 0), hit["score"])
        for rank, chunk_id in enumerate(local_data["chunk_ids"]):
            scores[chunk_id] = max(scores.get(chunk_id, 0), 0.75 / (1 + rank * 0.05))
        for rank, chunk_id in enumerate(global_data["chunk_ids"]):
            scores[chunk_id] = max(scores.get(chunk_id, 0), 0.70 / (1 + rank * 0.05))
        candidate_ids = sorted(scores, key=lambda chunk_id: scores[chunk_id], reverse=True)[:40]
        chunks = self.db.get_chunks(candidate_ids)
        if request.document_ids:
            chunks = [c for c in chunks if c["document_id"] in request.document_ids]
        if not chunks:
            return QueryResponse(
                answer="Insufficient evidence in the selected papers.",
                standalone_question=question,
                citations=[],
                entities=self._unique_entities(local_data, global_data),
                relations=self._unique_relations(local_data, global_data),
            )
        rerank_scores = await asyncio.to_thread(
            self.embedder.rerank, question, [c["content"] for c in chunks]
        )
        for chunk, rerank in zip(chunks, rerank_scores, strict=True):
            chunk["retrieval_score"] = scores.get(chunk["id"], 0)
            chunk["rerank_score"] = rerank
        chunks.sort(key=lambda item: item["rerank_score"], reverse=True)
        chunks = chunks[: self.settings.top_k]
        documents = {d["id"]: d for d in self.db.list_documents()}
        citations = [
            Citation(
                chunk_id=c["id"],
                document_id=c["document_id"],
                title=documents.get(c["document_id"], {}).get("title", c["document_id"]),
                page=c["page"],
                modality=Modality(c["modality"]),
                quote=c["content"][:500],
                bbox=c["bbox"],
                asset_url=f"/api/assets/{c['id']}" if c.get("asset_path") else None,
                score=float(c["rerank_score"]),
            )
            for c in chunks
        ]
        evidence = "\n\n".join(
            f"[{index}] {documents.get(c['document_id'], {}).get('title', c['document_id'])}, "
            f"page {c['page']}, {c['modality']}\n{c['content']}"
            for index, c in enumerate(chunks, 1)
        )
        entities = self._unique_entities(local_data, global_data)
        relations = self._unique_relations(local_data, global_data)
        prompt = f"""Answer only from the supplied evidence. Cite every factual claim with [n].
If evidence is insufficient, say exactly:
Insufficient evidence in the selected papers.

Question: {question}
Graph entities: {json.dumps(entities, ensure_ascii=False)}
Graph relations: {json.dumps(relations, ensure_ascii=False)}
Evidence:
{evidence}
"""
        images = [c["asset_path"] for c in chunks if c.get("asset_path")][
            : self.settings.max_images
        ]
        answer = await self.llm.complete(prompt, role="vlm" if images else "query", images=images)
        return QueryResponse(
            answer=answer,
            standalone_question=question,
            citations=citations,
            entities=entities,
            relations=relations,
            retrieved_chunks=[
                {
                    "id": c["id"],
                    "document_id": c["document_id"],
                    "page": c["page"],
                    "modality": c["modality"],
                    "retrieval_score": c["retrieval_score"],
                    "rerank_score": c["rerank_score"],
                }
                for c in chunks
            ],
        )

    @staticmethod
    def _unique_entities(*contexts: dict[str, Any]) -> list[dict[str, Any]]:
        values: dict[str, dict[str, Any]] = {}
        for context in contexts:
            for entity in context["entities"]:
                values[entity.get("key", entity.get("name", ""))] = entity
        return list(values.values())

    @staticmethod
    def _unique_relations(*contexts: dict[str, Any]) -> list[dict[str, Any]]:
        values: dict[str, dict[str, Any]] = {}
        for context in contexts:
            for relation in context["relations"]:
                values[relation.get("id", repr(relation))] = relation
        return list(values.values())
