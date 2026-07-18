from __future__ import annotations

import asyncio
import hashlib
import uuid
from pathlib import Path
from typing import Any

from .config import Settings
from .db import SQLiteStore
from .embeddings import Embedder, HashEmbedder, LocalEmbedder
from .llm import LLM, FakeLLM, OpenAICompatibleLLM
from .pipeline import IndexingPipeline
from .retrieval import Retriever
from .stores import GraphStore, Neo4jStore, QdrantStore, VectorStore


class ApplicationServices:
    def __init__(
        self,
        settings: Settings,
        *,
        llm: LLM | None = None,
        embedder: Embedder | None = None,
        graph: GraphStore | None = None,
        vectors: VectorStore | None = None,
    ):
        self.settings = settings
        self.db = SQLiteStore(settings.sqlite_path)
        self.llm = llm or (
            FakeLLM() if settings.app_profile == "test" else OpenAICompatibleLLM(settings, self.db)
        )
        self.embedder = embedder or (
            HashEmbedder() if settings.app_profile == "test" else LocalEmbedder(settings)
        )
        self.graph = graph or Neo4jStore(settings)
        self.vectors = vectors or QdrantStore(settings)
        self.pipeline = IndexingPipeline(
            settings, self.db, self.llm, self.embedder, self.graph, self.vectors
        )
        self.retriever = Retriever(
            settings, self.db, self.llm, self.embedder, self.graph, self.vectors
        )
        self.queue: asyncio.Queue[tuple[str, str]] = asyncio.Queue()
        self.worker_task: asyncio.Task | None = None

    async def start(self, verify_external: bool = True) -> None:
        missing = self.settings.missing_cloud_credentials()
        if missing:
            raise RuntimeError(f"Missing cloud configuration: {', '.join(missing)}")
        if verify_external:
            await asyncio.to_thread(self.graph.health)
            await asyncio.to_thread(self.vectors.health)
            await asyncio.to_thread(self.graph.ensure_schema)
            await asyncio.to_thread(self.vectors.ensure_collections, self.embedder.dimension)
        self.worker_task = asyncio.create_task(self._worker(), name="indexing-worker")
        for job in self.db.pending_jobs():
            await self.queue.put((job["id"], job["document_id"]))

    async def stop(self) -> None:
        if self.worker_task:
            self.worker_task.cancel()
            await asyncio.gather(self.worker_task, return_exceptions=True)
        close = getattr(self.graph, "close", None)
        if close:
            await asyncio.to_thread(close)

    async def _worker(self) -> None:
        while True:
            job_id, document_id = await self.queue.get()
            try:
                await self.pipeline.run(job_id, document_id)
            except Exception:
                pass
            finally:
                self.queue.task_done()

    async def add_document(self, filename: str, content: bytes) -> dict[str, Any]:
        if not filename.lower().endswith(".pdf"):
            raise ValueError("Only PDF files are supported")
        if not content.startswith(b"%PDF"):
            raise ValueError("Uploaded file is not a valid PDF")
        if len(content) > 100 * 1024 * 1024:
            raise ValueError("PDF exceeds the 100 MB limit")
        digest = hashlib.sha256(content).hexdigest()
        existing = self.db.find_by_hash(digest)
        if existing:
            return {"document_id": existing["id"], "job_id": None, "duplicate": True}
        document_id = str(uuid.uuid4())
        job_id = str(uuid.uuid4())
        safe_name = "".join(ch for ch in Path(filename).name if ch.isalnum() or ch in ".-_")
        path = self.settings.data_dir / "documents" / f"{document_id}_{safe_name}"
        path.write_bytes(content)
        self.db.create_document(
            document_id, Path(filename).stem, str(path.resolve()), digest, job_id
        )
        await self.queue.put((job_id, document_id))
        return {"document_id": document_id, "job_id": job_id, "duplicate": False}

    async def retry_job(self, job_id: str) -> dict[str, Any]:
        job = self.db.reset_job(job_id)
        if not job:
            raise KeyError(job_id)
        await self.queue.put((job_id, job["document_id"]))
        return self.db.get_job(job_id) or {}
