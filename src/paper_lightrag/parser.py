from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import re
import uuid
from pathlib import Path
from typing import Any

import fitz

from .config import Settings
from .embeddings import Embedder
from .llm import LLM
from .models import Modality, MultimodalChunk

logger = logging.getLogger(__name__)

TARGET_SECTIONS = {
    "abstract": "Abstract",
    "摘要": "Abstract",
    "introduction": "Introduction",
    "引言": "Introduction",
}
STOP_SECTIONS = {
    "keywords",
    "key words",
    "index terms",
    "related work",
    "literature review",
    "background",
    "method",
    "methods",
    "methodology",
    "materials and methods",
    "experiments",
    "experimental setup",
    "results",
    "discussion",
    "conclusion",
    "conclusions",
    "acknowledgements",
    "acknowledgments",
    "references",
}
NUMBERED_HEADING = re.compile(
    r"^\s*(?:(?P<decimal>\d+(?:\.\d+)*)|(?P<roman>[ivxlcdm]+))"
    r"(?:\s+|[.\-:)]+\s*)",
    re.IGNORECASE,
)
INLINE_TARGET = re.compile(
    r"^\s*(?:(?:section\s+)?(?:\d+(?:\.\d+)*|[ivxlcdm]+)"
    r"(?:\s+|[.\-:)]+\s*))?"
    r"(?P<name>abstract|introduction|摘要|引言)(?=\s|[:.\-–—·]|$)"
    r"\s*(?:[:.\-–—·]\s*)?(?P<body>.*)$",
    re.IGNORECASE,
)


def _hash(value: str | bytes) -> str:
    raw = value if isinstance(value, bytes) else value.encode("utf-8", errors="ignore")
    return hashlib.sha256(raw).hexdigest()


def _stable_id(namespace: str, value: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"paper-lightrag:{namespace}:{value}"))


class PaperParser:
    """Extract and chunk only the Abstract and Introduction text of a paper."""

    def __init__(self, settings: Settings, llm: LLM, embedder: Embedder | None = None):
        self.settings = settings
        self.llm = llm
        self.embedder = embedder

    async def parse(self, document_id: str, path: Path) -> list[MultimodalChunk]:
        if self.settings.chunk_strategy == "semantic" and self.embedder is None:
            raise ValueError("Semantic chunking requires an embedder")
        try:
            return await self._parse_docling(document_id, path)
        except Exception as exc:
            # The fallback remains fail-closed: it also selects only Abstract/Introduction.
            logger.warning("Docling parsing failed; using PyMuPDF fallback: %s", exc)
            return await self._parse_pymupdf(document_id, path)

    async def _parse_docling(self, document_id: str, path: Path) -> list[MultimodalChunk]:
        from docling.document_converter import DocumentConverter

        result = DocumentConverter().convert(path)
        pdf = fitz.open(path)
        chunks: list[MultimodalChunk] = []
        active_section: str | None = None
        section_path = ""
        root_level = 1
        text_buffer: list[tuple[str, int, tuple[float, float, float, float] | None]] = []

        async def flush_text() -> None:
            nonlocal text_buffer
            if not text_buffer or not active_section:
                text_buffer = []
                return
            joined = "\n".join(item[0] for item in text_buffer if item[0].strip())
            page = text_buffer[0][1]
            bbox = self._merge_bboxes([item[2] for item in text_buffer])
            for part in await self._split_text_async(joined):
                chunks.append(
                    self._chunk(
                        document_id,
                        len(chunks),
                        part,
                        section_path or active_section,
                        page,
                        bbox,
                    )
                )
            text_buffer = []

        try:
            for item, raw_level in result.document.iterate_items():
                label = str(
                    getattr(getattr(item, "label", "text"), "value", getattr(item, "label", "text"))
                ).lower()
                text = str(getattr(item, "text", "") or "").strip()
                prov = (getattr(item, "prov", None) or [None])[0]
                page = int(getattr(prov, "page_no", 1) or 1)
                bbox = self._bbox_tuple(getattr(prov, "bbox", None), pdf, page)
                level = (
                    self._heading_level(text)
                    if NUMBERED_HEADING.match(text)
                    else self._level_value(raw_level)
                )

                if self._is_heading_label(label):
                    await flush_text()
                    canonical = self._target_section_name(text)
                    if canonical:
                        active_section = canonical
                        section_path = text or canonical
                        root_level = level
                    elif active_section and level > root_level:
                        # Keep Introduction subsections inside the selected top-level section.
                        continue
                    else:
                        active_section = None
                        section_path = ""
                    continue

                if not text or self._ignore_label(label):
                    continue

                if not self._is_text_label(label):
                    # Figures, tables, formulas and captions are intentionally not indexed.
                    continue

                inline = self._inline_target(text)
                if inline:
                    await flush_text()
                    active_section, body = inline
                    section_path = text if not body else active_section
                    root_level = self._heading_level(text)
                    if not body:
                        continue
                    text = body
                elif not active_section:
                    continue
                elif self._is_stop_heading(text):
                    await flush_text()
                    active_section = None
                    section_path = ""
                    continue
                elif self._looks_like_heading(text):
                    heading_level = self._heading_level(text)
                    if heading_level > root_level:
                        continue
                    await flush_text()
                    active_section = None
                    section_path = ""
                    continue

                if text_buffer and text_buffer[-1][1] != page:
                    await flush_text()
                text_buffer.append((text, page, bbox))
            await flush_text()
        finally:
            pdf.close()

        if not chunks:
            raise ValueError("No Abstract or Introduction text found")
        return chunks

    async def _parse_pymupdf(self, document_id: str, path: Path) -> list[MultimodalChunk]:
        pdf = fitz.open(path)
        chunks: list[MultimodalChunk] = []
        active_section: str | None = None
        section_path = ""
        root_level = 1

        async def append_selected(
            selected: list[str], section: str | None, path_value: str, page_number: int
        ) -> None:
            if not selected or not section:
                return
            for part in await self._split_text_async("\n".join(selected)):
                chunks.append(
                    self._chunk(
                        document_id,
                        len(chunks),
                        part,
                        path_value or section,
                        page_number,
                        None,
                    )
                )

        try:
            for page_index, page in enumerate(pdf):
                selected: list[str] = []

                text = page.get_text("text", sort=True)
                for raw_line in text.splitlines():
                    line = raw_line.strip()
                    if not line:
                        continue
                    inline = self._inline_target(line)
                    if inline:
                        await append_selected(
                            selected, active_section, section_path, page_index + 1
                        )
                        selected = []
                        active_section, body = inline
                        section_path = line if not body else active_section
                        root_level = self._heading_level(line)
                        if body:
                            selected.append(body)
                        continue
                    canonical = self._target_section_name(line)
                    if canonical:
                        await append_selected(
                            selected, active_section, section_path, page_index + 1
                        )
                        selected = []
                        active_section = canonical
                        section_path = line
                        root_level = self._heading_level(line)
                        continue

                    if not active_section:
                        continue

                    if self._is_stop_heading(line):
                        await append_selected(
                            selected, active_section, section_path, page_index + 1
                        )
                        selected = []
                        active_section = None
                        section_path = ""
                        continue
                    if self._looks_like_heading(line):
                        level = self._heading_level(line)
                        if level > root_level:
                            continue
                        await append_selected(
                            selected, active_section, section_path, page_index + 1
                        )
                        selected = []
                        active_section = None
                        section_path = ""
                        continue
                    selected.append(line)
                await append_selected(selected, active_section, section_path, page_index + 1)
        finally:
            pdf.close()

        if not chunks:
            raise ValueError("PDF contains no extractable Abstract or Introduction text")
        return chunks

    async def _split_text_async(self, text: str) -> list[str]:
        if self.settings.chunk_strategy == "semantic":
            return await asyncio.to_thread(self._split_text, text)
        return self._split_text(text)

    def _split_text(self, text: str) -> list[str]:
        strategy = self.settings.chunk_strategy
        if strategy == "overlap":
            return self._split_overlap(text, self.settings.chunk_overlap)
        if strategy == "semantic":
            return self._split_semantic(text)
        if strategy == "punctuation":
            return self._split_punctuation(text)
        raise ValueError(f"Unsupported chunk strategy: {strategy}")

    def _split_overlap(self, text: str, overlap: int) -> list[str]:
        words = re.findall(r"\S+", text)
        if not words:
            return []
        size = self.settings.chunk_tokens
        result: list[str] = []
        start = 0
        while start < len(words):
            result.append(" ".join(words[start : start + size]))
            if start + size >= len(words):
                break
            start += size - overlap
        return result

    def _split_punctuation(self, text: str) -> list[str]:
        normalized = text.strip()
        if not normalized:
            return []
        segments = [
            match.group(0).strip()
            for match in re.finditer(r".+?(?:[.!?;。！？；]+(?=\s|$)|\n+|$)", normalized, re.DOTALL)
            if match.group(0).strip()
        ]
        result: list[str] = []
        for segment in segments:
            if len(segment.split()) <= self.settings.chunk_tokens:
                result.append(" ".join(segment.split()))
            else:
                result.extend(self._split_overlap(segment, overlap=0))
        return result

    def _split_semantic(self, text: str) -> list[str]:
        sentences = self._split_punctuation(text)
        if len(sentences) <= 1:
            return sentences
        if self.embedder is None:
            raise ValueError("Semantic chunking requires an embedder")
        vectors = self.embedder.encode(sentences)
        if len(vectors) != len(sentences):
            raise ValueError("Embedder returned a different number of vectors than sentences")

        result: list[str] = []
        current = [sentences[0]]
        current_words = len(sentences[0].split())
        for index in range(1, len(sentences)):
            sentence = sentences[index]
            sentence_words = len(sentence.split())
            similarity = self._cosine(vectors[index - 1], vectors[index])
            semantic_break = similarity < self.settings.semantic_similarity_threshold
            size_break = current_words + sentence_words > self.settings.chunk_tokens
            if current and (semantic_break or size_break):
                result.append(" ".join(current))
                current = []
                current_words = 0
            current.append(sentence)
            current_words += sentence_words
        if current:
            result.append(" ".join(current))
        return result

    @staticmethod
    def _cosine(left: list[float], right: list[float]) -> float:
        if len(left) != len(right):
            raise ValueError("Embedding dimensions do not match")
        dot = sum(a * b for a, b in zip(left, right, strict=True))
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0

    @classmethod
    def _target_section_name(cls, section: str) -> str | None:
        normalized = cls._normalize_heading(section)
        return TARGET_SECTIONS.get(normalized)

    @classmethod
    def _is_target_section(cls, section: str) -> bool:
        return cls._target_section_name(section) is not None

    @staticmethod
    def _normalize_heading(value: str) -> str:
        normalized = " ".join(value.strip().split())
        normalized = re.sub(r"^section\s+", "", normalized, flags=re.IGNORECASE)
        normalized = NUMBERED_HEADING.sub("", normalized)
        return normalized.casefold().strip(" \t\r\n.:;-–—()[]")

    @classmethod
    def _inline_target(cls, text: str) -> tuple[str, str] | None:
        match = INLINE_TARGET.match(text)
        if not match:
            return None
        canonical = TARGET_SECTIONS[match.group("name").casefold()]
        return canonical, match.group("body").strip()

    @classmethod
    def _is_stop_heading(cls, text: str) -> bool:
        normalized = cls._normalize_heading(text)
        return any(
            normalized == value or normalized.startswith(f"{value}:") for value in STOP_SECTIONS
        )

    @classmethod
    def _looks_like_heading(cls, text: str) -> bool:
        if len(text) > 160 or len(text.split()) > 20:
            return False
        if cls._is_target_section(text) or cls._is_stop_heading(text):
            return True
        if NUMBERED_HEADING.match(text):
            return True
        letters = "".join(character for character in text if character.isalpha())
        if letters and letters.isupper():
            return True
        return text.istitle() and not text.rstrip().endswith((".", "!", "?", "。", "！", "？"))

    @staticmethod
    def _heading_level(text: str) -> int:
        match = NUMBERED_HEADING.match(text)
        if not match:
            return 1
        decimal = match.group("decimal")
        return len(decimal.split(".")) if decimal else 1

    @staticmethod
    def _level_value(value: Any) -> int:
        try:
            return max(1, int(value))
        except (TypeError, ValueError):
            return 1

    @staticmethod
    def _is_heading_label(label: str) -> bool:
        return "section" in label or label in {"title", "heading"}

    @staticmethod
    def _is_text_label(label: str) -> bool:
        return not any(
            value in label
            for value in ("picture", "figure", "table", "formula", "equation", "caption")
        )

    @staticmethod
    def _ignore_label(label: str) -> bool:
        return any(value in label for value in ("page_header", "page_footer", "footnote"))

    @staticmethod
    def _bbox_tuple(
        bbox: Any, pdf: fitz.Document, page: int
    ) -> tuple[float, float, float, float] | None:
        if bbox is None or not (1 <= page <= len(pdf)):
            return None
        page_height = pdf[page - 1].rect.height
        try:
            if hasattr(bbox, "to_top_left_origin"):
                bbox = bbox.to_top_left_origin(page_height)
            values = tuple(float(getattr(bbox, name)) for name in ("l", "t", "r", "b"))
        except Exception:
            try:
                values = tuple(float(x) for x in bbox)
            except Exception:
                return None
        return values if len(values) == 4 else None

    @staticmethod
    def _merge_bboxes(
        boxes: list[tuple[float, float, float, float] | None],
    ) -> tuple[float, float, float, float] | None:
        present = [box for box in boxes if box is not None]
        if not present:
            return None
        return (
            min(box[0] for box in present),
            min(box[1] for box in present),
            max(box[2] for box in present),
            max(box[3] for box in present),
        )

    @staticmethod
    def _chunk(
        document_id: str,
        ordinal: int,
        content: str,
        section: str,
        page: int,
        bbox: tuple[float, float, float, float] | None,
    ) -> MultimodalChunk:
        content_hash = _hash(f"{Modality.TEXT}:{section}:{page}:{content}")
        return MultimodalChunk(
            id=_stable_id("chunk", f"{document_id}:{content_hash}"),
            document_id=document_id,
            ordinal=ordinal,
            modality=Modality.TEXT,
            content=content,
            section_path=section,
            page=page,
            bbox=bbox,
            content_hash=content_hash,
        )
