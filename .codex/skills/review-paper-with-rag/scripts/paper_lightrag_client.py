#!/usr/bin/env python3
"""Small command-line client for the project's PaperLightRAG API."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx

TERMINAL_JOB_STATES = {"ready", "failed"}


class ClientError(RuntimeError):
    """A user-facing API or transport error."""


def print_json(value: Any, *, stream: Any = sys.stdout) -> None:
    json.dump(value, stream, ensure_ascii=False, indent=2)
    stream.write("\n")


def request_json(client: httpx.Client, method: str, path: str, **kwargs: Any) -> Any:
    try:
        response = client.request(method, path, **kwargs)
    except httpx.HTTPError as exc:
        raise ClientError(f"{method} {path} failed: {exc}") from exc
    if response.is_error:
        body = response.text.strip()[:2000]
        raise ClientError(f"{method} {path} returned HTTP {response.status_code}: {body}")
    try:
        return response.json()
    except ValueError as exc:
        body = response.text.strip()[:2000]
        raise ClientError(f"{method} {path} returned non-JSON content: {body}") from exc


def check_pdf(path: Path) -> None:
    if not path.is_file():
        raise ClientError(f"PDF does not exist: {path}")
    if path.suffix.casefold() != ".pdf":
        raise ClientError(f"Expected a .pdf file: {path}")
    if path.stat().st_size > 100 * 1024 * 1024:
        raise ClientError("PDF exceeds the API limit of 100 MB")
    with path.open("rb") as handle:
        if handle.read(4) != b"%PDF":
            raise ClientError("File does not start with a PDF header")


def upload(client: httpx.Client, filename: str) -> dict[str, Any]:
    path = Path(filename).expanduser().resolve()
    check_pdf(path)
    with path.open("rb") as handle:
        value = request_json(
            client,
            "POST",
            "/api/documents",
            files={"file": (path.name, handle, "application/pdf")},
        )
    if not isinstance(value, dict) or not value.get("document_id"):
        raise ClientError("Upload response is missing document_id")
    return value


def wait_for_job(
    client: httpx.Client, job_id: str, *, timeout: float, interval: float
) -> tuple[dict[str, Any], int]:
    deadline = time.monotonic() + timeout
    previous: tuple[Any, Any] | None = None
    while True:
        value = request_json(client, "GET", f"/api/jobs/{job_id}")
        if not isinstance(value, dict):
            raise ClientError("Job response is not a JSON object")
        status = value.get("status")
        progress = value.get("progress")
        state = (status, progress)
        if state != previous:
            print_json({"status": status, "progress": progress}, stream=sys.stderr)
            previous = state
        if status in TERMINAL_JOB_STATES:
            return value, 0 if status == "ready" else 2
        if time.monotonic() >= deadline:
            raise ClientError(f"Timed out waiting for job {job_id} after {timeout:g} seconds")
        time.sleep(interval)


def load_history(filename: str | None) -> list[dict[str, str]]:
    if not filename:
        return []
    path = Path(filename).expanduser().resolve()
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ClientError(f"Cannot read history JSON from {path}: {exc}") from exc
    if not isinstance(value, list):
        raise ClientError("History JSON must be a list of {role, content} objects")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url",
        default=os.getenv("PAPER_LIGHTRAG_URL", "http://127.0.0.1:8000"),
        help="PaperLightRAG API base URL",
    )
    parser.add_argument("--request-timeout", type=float, default=120.0)
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("health", help="Check API and dependency health")
    subparsers.add_parser("documents", help="List indexed documents")

    upload_parser = subparsers.add_parser("upload", help="Upload one PDF")
    upload_parser.add_argument("pdf")

    ingest_parser = subparsers.add_parser("ingest", help="Upload a PDF and wait for indexing")
    ingest_parser.add_argument("pdf")
    ingest_parser.add_argument("--timeout", type=float, default=1800.0)
    ingest_parser.add_argument("--interval", type=float, default=2.0)

    job_parser = subparsers.add_parser("job", help="Get one indexing job")
    job_parser.add_argument("job_id")

    wait_parser = subparsers.add_parser("wait", help="Wait for one indexing job")
    wait_parser.add_argument("job_id")
    wait_parser.add_argument("--timeout", type=float, default=1800.0)
    wait_parser.add_argument("--interval", type=float, default=2.0)

    retry_parser = subparsers.add_parser("retry", help="Retry a failed indexing job")
    retry_parser.add_argument("job_id")

    query_parser = subparsers.add_parser("query", help="Run a RAG query")
    query_parser.add_argument("question")
    query_parser.add_argument("--document-id", action="append", default=[])
    query_parser.add_argument(
        "--mode",
        choices=("naive", "local", "global", "hybrid", "mix"),
        default="mix",
    )
    query_parser.add_argument("--history-file")

    graph_parser = subparsers.add_parser("graph", help="Read a graph neighborhood")
    graph_parser.add_argument("--entity")
    graph_parser.add_argument("--document-id")
    graph_parser.add_argument("--depth", type=int, choices=(1, 2, 3), default=1)
    return parser


def run(args: argparse.Namespace, client: httpx.Client) -> int:
    if args.command == "health":
        value = request_json(client, "GET", "/health")
        print_json(value)
        return 0 if isinstance(value, dict) and value.get("ok") is True else 2
    if args.command == "documents":
        print_json(request_json(client, "GET", "/api/documents"))
        return 0
    if args.command == "upload":
        print_json(upload(client, args.pdf))
        return 0
    if args.command == "ingest":
        uploaded = upload(client, args.pdf)
        if uploaded.get("duplicate"):
            documents = request_json(client, "GET", "/api/documents")
            existing = next(
                (
                    item
                    for item in documents
                    if isinstance(item, dict) and item.get("id") == uploaded["document_id"]
                ),
                None,
            )
            print_json({"upload": uploaded, "document": existing})
            return 0 if existing and existing.get("status") == "ready" else 2
        if not uploaded.get("job_id"):
            raise ClientError("Upload response is missing job_id for a new document")
        job, exit_code = wait_for_job(
            client,
            str(uploaded["job_id"]),
            timeout=max(0.1, args.timeout),
            interval=min(60.0, max(0.2, args.interval)),
        )
        print_json({"upload": uploaded, "job": job})
        return exit_code
    if args.command == "job":
        print_json(request_json(client, "GET", f"/api/jobs/{args.job_id}"))
        return 0
    if args.command == "wait":
        value, exit_code = wait_for_job(
            client,
            args.job_id,
            timeout=max(0.1, args.timeout),
            interval=min(60.0, max(0.2, args.interval)),
        )
        print_json(value)
        return exit_code
    if args.command == "retry":
        print_json(request_json(client, "POST", f"/api/jobs/{args.job_id}/retry"))
        return 0
    if args.command == "query":
        payload = {
            "question": args.question,
            "document_ids": args.document_id,
            "mode": args.mode,
            "history": load_history(args.history_file),
        }
        print_json(request_json(client, "POST", "/api/query", json=payload))
        return 0
    if args.command == "graph":
        params = {
            "entity": args.entity,
            "document_id": args.document_id,
            "depth": args.depth,
        }
        print_json(request_json(client, "GET", "/api/graph", params=params))
        return 0
    raise ClientError(f"Unknown command: {args.command}")


def main() -> int:
    args = build_parser().parse_args()
    try:
        with httpx.Client(
            base_url=args.base_url.rstrip("/"),
            timeout=args.request_timeout,
            follow_redirects=True,
        ) as client:
            return run(args, client)
    except ClientError as exc:
        print_json({"ok": False, "error": str(exc)}, stream=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
