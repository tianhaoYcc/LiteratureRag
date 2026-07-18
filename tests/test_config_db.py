from __future__ import annotations

import hashlib

from paper_lightrag.db import SQLiteStore
from paper_lightrag.models import JobStatus, Modality, MultimodalChunk


def test_cloud_placeholders_are_reported():
    from paper_lightrag.config import Settings

    missing = Settings(app_profile="cloud").missing_cloud_credentials()
    assert "NEO4J_URI" in missing
    assert "QDRANT_API_KEY" in missing


def test_sqlite_document_chunk_lifecycle(settings):
    db = SQLiteStore(settings.sqlite_path)
    db.create_document("doc", "Paper", "paper.pdf", "hash", "job")
    chunk = MultimodalChunk(
        id="chunk",
        document_id="doc",
        ordinal=0,
        modality=Modality.FIGURE,
        content="Figure content",
        page=2,
        bbox=(1, 2, 3, 4),
        content_hash=hashlib.sha256(b"figure").hexdigest(),
    )
    db.save_chunks([chunk])
    db.save_extraction("chunk", {"entities": [], "relations": []})
    db.update_job("job", JobStatus.READY, 1.0)

    assert db.get_job("job")["status"] == "ready"
    assert db.get_chunks(["chunk"])[0]["bbox"] == [1, 2, 3, 4]
    assert db.list_documents()[0]["figure_count"] == 1
    db.delete_document("doc")
    assert db.get_chunks(["chunk"]) == []
