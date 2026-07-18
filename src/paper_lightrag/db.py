from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .models import JobStatus, MultimodalChunk

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, file_path TEXT NOT NULL,
    content_hash TEXT NOT NULL UNIQUE, status TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY, document_id TEXT NOT NULL, status TEXT NOT NULL,
    progress REAL NOT NULL DEFAULT 0, error TEXT,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(document_id) REFERENCES documents(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY, document_id TEXT NOT NULL, ordinal INTEGER NOT NULL,
    modality TEXT NOT NULL, content TEXT NOT NULL, caption TEXT NOT NULL,
    section_path TEXT NOT NULL, page INTEGER NOT NULL, bbox_json TEXT,
    asset_path TEXT, content_hash TEXT NOT NULL,
    FOREIGN KEY(document_id) REFERENCES documents(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id, ordinal);
CREATE TABLE IF NOT EXISTS extractions (
    chunk_id TEXT PRIMARY KEY, result_json TEXT NOT NULL,
    FOREIGN KEY(chunk_id) REFERENCES chunks(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS llm_cache (
    cache_key TEXT PRIMARY KEY, value TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""


class SQLiteStore:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.RLock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
        conn.execute("PRAGMA foreign_keys=ON")
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def create_document(
        self, document_id: str, title: str, file_path: str, content_hash: str, job_id: str
    ) -> None:
        with self._lock, self.connection() as conn:
            conn.execute(
                "INSERT INTO documents(id,title,file_path,content_hash,status) VALUES(?,?,?,?,?)",
                (document_id, title, file_path, content_hash, JobStatus.QUEUED),
            )
            conn.execute(
                "INSERT INTO jobs(id,document_id,status) VALUES(?,?,?)",
                (job_id, document_id, JobStatus.QUEUED),
            )

    def update_job(
        self, job_id: str, status: JobStatus, progress: float, error: str | None = None
    ) -> None:
        with self._lock, self.connection() as conn:
            conn.execute(
                """UPDATE jobs SET status=?,progress=?,error=?,updated_at=CURRENT_TIMESTAMP
                WHERE id=?""",
                (status, progress, error, job_id),
            )
            conn.execute(
                "UPDATE documents SET status=? WHERE id=(SELECT document_id FROM jobs WHERE id=?)",
                (status, job_id),
            )

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            return dict(row) if row else None

    def pending_jobs(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs WHERE status NOT IN (?,?) ORDER BY updated_at",
                (JobStatus.READY, JobStatus.FAILED),
            ).fetchall()
            return [dict(row) for row in rows]

    def reset_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock, self.connection() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if not row:
                return None
            conn.execute(
                """UPDATE jobs SET status=?,progress=0,error=NULL,updated_at=CURRENT_TIMESTAMP
                WHERE id=?""",
                (JobStatus.QUEUED, job_id),
            )
            return dict(row)

    def list_documents(self) -> list[dict[str, Any]]:
        sql = """
        SELECT d.*, COUNT(c.id) AS chunk_count,
          SUM(CASE WHEN c.modality='figure' THEN 1 ELSE 0 END) AS figure_count,
          SUM(CASE WHEN c.modality='table' THEN 1 ELSE 0 END) AS table_count,
          SUM(CASE WHEN c.modality='formula' THEN 1 ELSE 0 END) AS formula_count
        FROM documents d LEFT JOIN chunks c ON c.document_id=d.id
        GROUP BY d.id ORDER BY d.created_at DESC
        """
        with self.connection() as conn:
            return [dict(row) for row in conn.execute(sql).fetchall()]

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id=?", (document_id,)).fetchone()
            return dict(row) if row else None

    def find_by_hash(self, content_hash: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE content_hash=?", (content_hash,)
            ).fetchone()
            return dict(row) if row else None

    def save_chunks(self, chunks: list[MultimodalChunk]) -> None:
        values = [
            (
                c.id,
                c.document_id,
                c.ordinal,
                c.modality,
                c.content,
                c.caption,
                c.section_path,
                c.page,
                json.dumps(c.bbox) if c.bbox else None,
                c.asset_path,
                c.content_hash,
            )
            for c in chunks
        ]
        with self._lock, self.connection() as conn:
            conn.executemany(
                """INSERT OR REPLACE INTO chunks
                (id,document_id,ordinal,modality,content,caption,section_path,page,bbox_json,asset_path,content_hash)
                VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                values,
            )

    def get_chunks(self, ids: list[str]) -> list[dict[str, Any]]:
        if not ids:
            return []
        marks = ",".join("?" for _ in ids)
        with self.connection() as conn:
            rows = conn.execute(f"SELECT * FROM chunks WHERE id IN ({marks})", ids).fetchall()
        by_id = {row["id"]: self._decode_chunk(row) for row in rows}
        return [by_id[value] for value in ids if value in by_id]

    def list_chunks(self, document_id: str) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM chunks WHERE document_id=? ORDER BY ordinal", (document_id,)
            ).fetchall()
        return [self._decode_chunk(row) for row in rows]

    @staticmethod
    def _decode_chunk(row: sqlite3.Row) -> dict[str, Any]:
        value = dict(row)
        value["bbox"] = json.loads(value.pop("bbox_json")) if value.get("bbox_json") else None
        return value

    def save_extraction(self, chunk_id: str, value: dict[str, Any]) -> None:
        with self._lock, self.connection() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO extractions(chunk_id,result_json) VALUES(?,?)",
                (chunk_id, json.dumps(value, ensure_ascii=False)),
            )

    def get_extraction(self, chunk_id: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT result_json FROM extractions WHERE chunk_id=?", (chunk_id,)
            ).fetchone()
            return json.loads(row[0]) if row else None

    def cache_get(self, key: str) -> str | None:
        with self.connection() as conn:
            row = conn.execute("SELECT value FROM llm_cache WHERE cache_key=?", (key,)).fetchone()
            return str(row[0]) if row else None

    def cache_set(self, key: str, value: str) -> None:
        with self._lock, self.connection() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO llm_cache(cache_key,value) VALUES(?,?)", (key, value)
            )

    def delete_document(self, document_id: str) -> None:
        with self._lock, self.connection() as conn:
            conn.execute("DELETE FROM documents WHERE id=?", (document_id,))
