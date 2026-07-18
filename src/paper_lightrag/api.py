from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse

from .config import Settings, get_settings
from .models import QueryRequest, QueryResponse
from .service import ApplicationServices


def create_app(
    settings: Settings | None = None,
    services: ApplicationServices | None = None,
    *,
    verify_external: bool = True,
) -> FastAPI:
    resolved_settings = settings or get_settings()
    resolved_services = services or ApplicationServices(resolved_settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = resolved_services
        await resolved_services.start(verify_external=verify_external)
        try:
            yield
        finally:
            await resolved_services.stop()

    app = FastAPI(
        title="PaperLightRAG",
        version="0.1.0",
        description="Clean-room LightRAG for paper abstracts and introductions",
        lifespan=lifespan,
    )

    def svc(request: Request) -> ApplicationServices:
        return request.app.state.services

    @app.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        service = svc(request)

        async def check(name: str, func: Any) -> tuple[str, dict[str, Any]]:
            try:
                return name, await asyncio.to_thread(func)
            except Exception as exc:
                return name, {"ok": False, "error": str(exc)}

        neo4j, qdrant = await asyncio.gather(
            check("neo4j", service.graph.health), check("qdrant", service.vectors.health)
        )
        model_configured = not (
            "replace-me" in service.settings.openai_api_key
            and service.settings.app_profile != "test"
        )
        components = {neo4j[0]: neo4j[1], qdrant[0]: qdrant[1]}
        components["models"] = {"ok": model_configured}
        return {
            "ok": all(item.get("ok") for item in components.values()),
            "profile": service.settings.app_profile,
            "components": components,
            "indexing": {
                "scope": ["abstract", "introduction"],
                "modalities": ["text"],
                "chunk_strategy": service.settings.chunk_strategy,
                "chunk_words": service.settings.chunk_tokens,
                "chunk_overlap_words": service.settings.chunk_overlap,
                "semantic_similarity_threshold": service.settings.semantic_similarity_threshold,
            },
        }

    @app.post("/api/documents", status_code=202)
    async def upload_document(
        request: Request, file: Annotated[UploadFile, File()]
    ) -> dict[str, Any]:
        try:
            return await svc(request).add_document(file.filename or "paper.pdf", await file.read())
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/documents")
    async def list_documents(request: Request) -> list[dict[str, Any]]:
        return svc(request).db.list_documents()

    @app.delete("/api/documents/{document_id}", status_code=204)
    async def delete_document(document_id: str, request: Request) -> None:
        try:
            await svc(request).pipeline.delete_document(document_id)
        except KeyError as exc:
            raise HTTPException(404, "Document not found") from exc

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str, request: Request) -> dict[str, Any]:
        job = svc(request).db.get_job(job_id)
        if not job:
            raise HTTPException(404, "Job not found")
        return job

    @app.post("/api/jobs/{job_id}/retry")
    async def retry_job(job_id: str, request: Request) -> dict[str, Any]:
        try:
            return await svc(request).retry_job(job_id)
        except KeyError as exc:
            raise HTTPException(404, "Job not found") from exc

    @app.post("/api/query", response_model=QueryResponse)
    async def query_papers(body: QueryRequest, request: Request) -> QueryResponse:
        return await svc(request).retriever.query(body)

    @app.get("/api/graph")
    async def get_graph(
        request: Request,
        entity: str | None = None,
        document_id: str | None = None,
        depth: int = Query(1, ge=1, le=3),
    ) -> dict[str, Any]:
        return await asyncio.to_thread(svc(request).graph.graph, entity, document_id, depth)

    @app.get("/api/assets/{chunk_id}")
    async def get_asset(chunk_id: str, request: Request) -> FileResponse:
        chunks = svc(request).db.get_chunks([chunk_id])
        if not chunks or not chunks[0].get("asset_path"):
            raise HTTPException(404, "Asset not found")
        path = Path(chunks[0]["asset_path"]).resolve()
        asset_root = (svc(request).settings.data_dir / "assets").resolve()
        if asset_root not in path.parents or not path.is_file():
            raise HTTPException(404, "Asset not found")
        return FileResponse(path)

    return app


app = create_app()


def run() -> None:
    import uvicorn

    uvicorn.run("paper_lightrag.api:app", host="127.0.0.1", port=8000, reload=False)
