from __future__ import annotations

import hashlib

import pytest
from conftest import FakeGraph

from paper_lightrag.db import SQLiteStore
from paper_lightrag.embeddings import HashEmbedder
from paper_lightrag.llm import FakeLLM
from paper_lightrag.models import Modality, MultimodalChunk, QueryRequest
from paper_lightrag.pipeline import IndexingPipeline
from paper_lightrag.retrieval import Retriever
from paper_lightrag.stores import MemoryVectorStore


@pytest.mark.parametrize("mode", ["naive", "local", "global", "hybrid", "mix"])
async def test_all_query_modes_return_grounded_answer(settings, mode):
    db = SQLiteStore(settings.sqlite_path)
    db.create_document("doc", "Test Paper", "paper.pdf", "hash", "job")
    chunk = MultimodalChunk(
        id="chunk",
        document_id="doc",
        ordinal=0,
        modality=Modality.TEXT,
        content="The transformer uses scaled dot product attention.",
        page=3,
        content_hash=hashlib.sha256(b"chunk").hexdigest(),
    )
    db.save_chunks([chunk])
    llm = FakeLLM()
    embedder = HashEmbedder()
    graph = FakeGraph()
    graph.upsert_document("doc", "Test Paper", [chunk])
    vectors = MemoryVectorStore()
    pipeline = IndexingPipeline(settings, db, llm, embedder, graph, vectors)
    extraction = await llm.structured(
        chunk.content,
        __import__("paper_lightrag.models", fromlist=["ExtractionResult"]).ExtractionResult,
    )
    pipeline._index_vectors([chunk], [extraction])
    retriever = Retriever(settings, db, llm, embedder, graph, vectors)

    response = await retriever.query(
        QueryRequest(question="How is attention computed?", document_ids=["doc"], mode=mode)
    )

    assert response.citations
    assert response.citations[0].page == 3
    assert "[1]" in response.answer
