from __future__ import annotations

from conftest import FakeGraph
from fastapi.testclient import TestClient

from paper_lightrag.api import create_app
from paper_lightrag.embeddings import HashEmbedder
from paper_lightrag.llm import FakeLLM
from paper_lightrag.service import ApplicationServices
from paper_lightrag.stores import MemoryVectorStore


def test_health_and_invalid_upload(settings):
    service = ApplicationServices(
        settings,
        llm=FakeLLM(),
        embedder=HashEmbedder(),
        graph=FakeGraph(),
        vectors=MemoryVectorStore(),
    )
    app = create_app(settings, service, verify_external=False)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        health_body = health.json()
        assert health_body["ok"] is True
        assert health_body["indexing"] == {
            "scope": ["abstract", "introduction"],
            "modalities": ["text"],
            "chunk_strategy": "overlap",
            "chunk_words": 100,
            "chunk_overlap_words": 10,
            "semantic_similarity_threshold": 0.65,
        }
        invalid = client.post(
            "/api/documents", files={"file": ("bad.pdf", b"not a pdf", "application/pdf")}
        )
        assert invalid.status_code == 400
