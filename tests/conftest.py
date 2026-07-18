from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from paper_lightrag.config import Settings


class FakeGraph:
    def __init__(self):
        self.documents: dict[str, Any] = {}
        self.extractions: list[tuple[str, Any]] = []

    def health(self):
        return {"ok": True, "backend": "fake"}

    def ensure_schema(self):
        return None

    def upsert_document(self, document_id, title, chunks):
        self.documents[document_id] = {"title": title, "chunks": chunks}

    def merge_extraction(self, chunk, extraction):
        self.extractions.append((chunk.id, extraction))

    def local_context(self, entity_names, document_ids):
        chunk_ids = [
            chunk.id
            for document in self.documents.values()
            for chunk in document["chunks"]
            if not document_ids or chunk.document_id in document_ids
        ]
        return {
            "entities": [{"key": "default:document", "name": "document"}],
            "relations": [],
            "chunk_ids": chunk_ids,
        }

    def global_context(self, relation_ids, document_ids):
        chunk_ids = [
            chunk.id
            for document in self.documents.values()
            for chunk in document["chunks"]
            if not document_ids or chunk.document_id in document_ids
        ]
        return {
            "entities": [],
            "relations": [{"id": value, "description": "related"} for value in relation_ids],
            "chunk_ids": chunk_ids,
        }

    def delete_document(self, document_id):
        self.documents.pop(document_id, None)

    def graph(self, entity=None, document_id=None, depth=1):
        return {"nodes": [], "edges": []}


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    value = Settings(
        app_profile="test",
        data_dir=tmp_path / "data",
        sqlite_path=tmp_path / "data" / "test.db",
        chunk_tokens=100,
        chunk_overlap=10,
        top_k=8,
    )
    value.prepare_directories()
    return value
