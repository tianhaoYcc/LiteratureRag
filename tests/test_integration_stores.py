from __future__ import annotations

import os

import pytest

from paper_lightrag.config import Settings
from paper_lightrag.stores import Neo4jStore, QdrantStore


@pytest.mark.integration
def test_local_database_connectivity_and_schema():
    if os.getenv("RUN_LOCAL_INTEGRATION") != "1":
        pytest.skip("set RUN_LOCAL_INTEGRATION=1 after starting docker compose")
    settings = Settings(
        app_profile="local",
        neo4j_uri="neo4j://localhost:7687",
        neo4j_password="local-password",
        qdrant_url="http://localhost:6333",
        qdrant_api_key=None,
    )
    graph = Neo4jStore(settings)
    vectors = QdrantStore(settings)
    try:
        assert graph.health()["ok"] is True
        graph.ensure_schema()
        assert vectors.health()["ok"] is True
        vectors.ensure_collections(768)
    finally:
        graph.close()


@pytest.mark.cloud
def test_cloud_database_connectivity():
    if os.getenv("RUN_CLOUD_INTEGRATION") != "1":
        pytest.skip("set RUN_CLOUD_INTEGRATION=1 with a populated .env")
    settings = Settings(app_profile="cloud")
    assert not settings.missing_cloud_credentials()
    graph = Neo4jStore(settings)
    vectors = QdrantStore(settings)
    try:
        assert graph.health()["ok"] is True
        assert vectors.health()["ok"] is True
    finally:
        graph.close()
