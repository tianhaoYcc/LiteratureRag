from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_profile: Literal["cloud", "local", "test"] = "cloud"
    workspace_id: str = "default"
    data_dir: Path = Path("./data")
    sqlite_path: Path = Path("./data/paper_lightrag.db")

    neo4j_uri: str = "neo4j+s://your-instance.databases.neo4j.io"
    neo4j_username: str = "neo4j"
    neo4j_password: str = "replace-me"
    neo4j_database: str = "neo4j"
    qdrant_url: str = "https://your-cluster.cloud.qdrant.io:6333"
    qdrant_api_key: str | None = "replace-me"

    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = "replace-me"
    extract_model: str = "gpt-4.1-mini"
    query_model: str = "gpt-4.1"
    vlm_model: str = "gpt-4.1-mini"

    embedding_model: str = "BAAI/bge-base-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"
    embedding_device: str = "auto"
    chunk_strategy: Literal["overlap", "semantic", "punctuation"] = "overlap"
    chunk_tokens: int = Field(600, ge=100, le=4000)
    chunk_overlap: int = Field(100, ge=0, le=1000)
    semantic_similarity_threshold: float = Field(0.65, ge=-1.0, le=1.0)
    top_k: int = Field(8, ge=1, le=50)
    max_images: int = Field(3, ge=0, le=10)

    @model_validator(mode="after")
    def validate_profile(self) -> Settings:
        if self.chunk_strategy == "overlap" and self.chunk_overlap >= self.chunk_tokens:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_TOKENS")
        return self

    def prepare_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        for name in ("documents", "assets", "pages"):
            (self.data_dir / name).mkdir(parents=True, exist_ok=True)

    def missing_cloud_credentials(self) -> list[str]:
        if self.app_profile != "cloud":
            return []
        missing: list[str] = []
        values = {
            "NEO4J_URI": self.neo4j_uri,
            "NEO4J_PASSWORD": self.neo4j_password,
            "QDRANT_URL": self.qdrant_url,
            "QDRANT_API_KEY": self.qdrant_api_key or "",
            "OPENAI_API_KEY": self.openai_api_key,
        }
        for key, value in values.items():
            if not value or "replace-me" in value or "your-" in value:
                missing.append(key)
        return missing


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.prepare_directories()
    return settings
