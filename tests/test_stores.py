from __future__ import annotations

from paper_lightrag.embeddings import HashEmbedder
from paper_lightrag.stores import MemoryVectorStore, normalize_entity


def test_normalize_entity():
    assert normalize_entity("  Large   Language MODEL ") == "large language model"


def test_memory_vector_search_and_delete():
    embedder = HashEmbedder()
    store = MemoryVectorStore()
    store.ensure_collections(embedder.dimension)
    vector = embedder.encode(["attention model"])[0]
    store.upsert(
        "chunks",
        [
            {
                "point_id": "point",
                "payload": {
                    "workspace_id": "default",
                    "document_id": "doc",
                    "chunk_id": "chunk",
                },
            }
        ],
        [vector],
    )
    assert store.search("chunks", vector, 5, ["doc"])[0]["chunk_id"] == "chunk"
    store.delete_document("doc")
    assert store.search("chunks", vector, 5, []) == []
