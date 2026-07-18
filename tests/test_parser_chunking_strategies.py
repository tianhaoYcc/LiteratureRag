from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import fitz
import pytest

from paper_lightrag.config import Settings
from paper_lightrag.llm import FakeLLM
from paper_lightrag.models import Modality
from paper_lightrag.parser import PaperParser


def _settings(tmp_path: Path, **overrides: object) -> Settings:
    values: dict[str, object] = {
        "app_profile": "test",
        "data_dir": tmp_path / "data",
        "sqlite_path": tmp_path / "data" / "test.db",
        "chunk_strategy": "overlap",
        "chunk_tokens": 100,
        "chunk_overlap": 20,
    }
    values.update(overrides)
    return Settings(**values)


class _NoVLMCalls(FakeLLM):
    async def complete(
        self, prompt: str, role: str = "query", images: list[str] | None = None
    ) -> str:
        raise AssertionError("Abstract/Introduction text-only parsing must not call the VLM")


class _TopicEmbedder:
    """Small deterministic semantic embedder; it deliberately has no model dependency."""

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lowered = text.lower()
            if "graph" in lowered or "entity" in lowered or "provenance" in lowered:
                vectors.append([1.0, 0.0])
            elif "vision" in lowered or "pixel" in lowered or "image" in lowered:
                vectors.append([0.0, 1.0])
            else:
                vectors.append([2**-0.5, 2**-0.5])
        return vectors


def _install_fake_docling(monkeypatch: pytest.MonkeyPatch, items: list[object]) -> None:
    document = SimpleNamespace(iterate_items=lambda: iter((item, 1) for item in items))
    result = SimpleNamespace(document=document)

    class DocumentConverter:
        def convert(self, _path: Path) -> object:
            return result

    package = ModuleType("docling")
    package.__path__ = []  # type: ignore[attr-defined]
    converter = ModuleType("docling.document_converter")
    converter.DocumentConverter = DocumentConverter  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "docling", package)
    monkeypatch.setitem(sys.modules, "docling.document_converter", converter)


def _docling_item(label: str, text: str, page: int = 1) -> object:
    return SimpleNamespace(
        label=SimpleNamespace(value=label),
        text=text,
        prov=[SimpleNamespace(page_no=page, bbox=None)],
    )


def _write_text_pdf(path: Path, text: str) -> None:
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), text, fontsize=10)
    pdf.save(path)
    pdf.close()


@pytest.mark.asyncio
async def test_docling_keeps_only_abstract_and_introduction_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    items = [
        _docling_item("title", "A Paper Title"),
        _docling_item("section_header", "Abstract"),
        _docling_item("text", "ABSTRACT_ONLY_TOKEN summarizes the proposed method."),
        # Even inside a selected section, non-text modalities are outside the new scope.
        _docling_item("picture", "FIGURE_MUST_NOT_BE_INDEXED"),
        _docling_item("section_header", "1 Introduction"),
        _docling_item("text", "INTRODUCTION_ONLY_TOKEN motivates the research problem."),
        _docling_item("section_header", "2 Related Work"),
        _docling_item("text", "RELATED_WORK_MUST_NOT_BE_INDEXED"),
        _docling_item("section_header", "3 Methods"),
        _docling_item("text", "METHODS_MUST_NOT_BE_INDEXED"),
        _docling_item("section_header", "References"),
        _docling_item("text", "REFERENCES_MUST_NOT_BE_INDEXED"),
    ]
    _install_fake_docling(monkeypatch, items)

    pdf_path = tmp_path / "paper.pdf"
    pdf = fitz.open()
    pdf.new_page()
    pdf.save(pdf_path)
    pdf.close()

    parser = PaperParser(_settings(tmp_path), _NoVLMCalls())
    chunks = await parser._parse_docling("paper-1", pdf_path)

    assert chunks
    assert {chunk.modality for chunk in chunks} == {Modality.TEXT}
    assert {chunk.section_path for chunk in chunks} == {"Abstract", "1 Introduction"}

    indexed = " ".join(chunk.content for chunk in chunks)
    assert "ABSTRACT_ONLY_TOKEN" in indexed
    assert "INTRODUCTION_ONLY_TOKEN" in indexed
    assert "FIGURE_MUST_NOT_BE_INDEXED" not in indexed
    assert "RELATED_WORK_MUST_NOT_BE_INDEXED" not in indexed
    assert "METHODS_MUST_NOT_BE_INDEXED" not in indexed
    assert "REFERENCES_MUST_NOT_BE_INDEXED" not in indexed


@pytest.mark.parametrize(
    ("section", "expected"),
    [
        ("Abstract", True),
        ("ABSTRACT", True),
        ("1 Introduction", True),
        ("I. INTRODUCTION", True),
        ("摘要", True),
        ("1 引言", True),
        ("Graphical Abstract", False),
        ("Related Work", False),
        ("2 Methods", False),
        ("Conclusion", False),
    ],
)
def test_target_section_heading_boundaries(tmp_path: Path, section: str, expected: bool) -> None:
    parser = PaperParser(_settings(tmp_path), FakeLLM())

    assert parser._is_target_section(section) is expected


def test_overlap_chunking_has_exact_window_and_overlap_boundaries(tmp_path: Path) -> None:
    parser = PaperParser(
        _settings(tmp_path, chunk_strategy="overlap", chunk_tokens=100, chunk_overlap=20),
        FakeLLM(),
    )
    words = [f"word-{index:03d}" for index in range(181)]

    chunks = parser._split_text(" ".join(words))
    chunk_words = [chunk.split() for chunk in chunks]

    assert [len(chunk) for chunk in chunk_words] == [100, 100, 21]
    assert chunk_words[0] == words[0:100]
    assert chunk_words[1] == words[80:180]
    assert chunk_words[2] == words[160:181]
    assert chunk_words[0][-20:] == chunk_words[1][:20]
    assert chunk_words[1][-20:] == chunk_words[2][:20]


def test_overlap_chunking_does_not_create_a_duplicate_tail_at_exact_limit(tmp_path: Path) -> None:
    parser = PaperParser(
        _settings(tmp_path, chunk_strategy="overlap", chunk_tokens=100, chunk_overlap=20),
        FakeLLM(),
    )
    text = " ".join(f"token-{index}" for index in range(100))

    assert parser._split_text(text) == [text]


def test_semantic_chunking_splits_at_topic_shift_but_keeps_coherent_sentences(
    tmp_path: Path,
) -> None:
    settings = _settings(
        tmp_path,
        chunk_strategy="semantic",
        semantic_similarity_threshold=0.60,
        chunk_tokens=100,
        chunk_overlap=0,
    )
    parser = PaperParser(settings, FakeLLM(), embedder=_TopicEmbedder())
    text = (
        "Graph entities encode relations. "
        "A knowledge graph retains provenance. "
        "Vision models process pixels. "
        "An image encoder learns visual features."
    )

    chunks = parser._split_text(text)

    assert chunks == [
        "Graph entities encode relations. A knowledge graph retains provenance.",
        "Vision models process pixels. An image encoder learns visual features.",
    ]
    assert " ".join(chunks).split() == text.split()


def test_semantic_chunking_handles_empty_and_single_sentence_inputs(tmp_path: Path) -> None:
    settings = _settings(
        tmp_path,
        chunk_strategy="semantic",
        semantic_similarity_threshold=0.60,
        chunk_tokens=100,
        chunk_overlap=0,
    )
    parser = PaperParser(settings, FakeLLM(), embedder=_TopicEmbedder())

    assert parser._split_text("  \n ") == []
    assert parser._split_text("A single graph sentence.") == ["A single graph sentence."]


def test_semantic_chunking_requires_an_embedder(tmp_path: Path) -> None:
    parser = PaperParser(_settings(tmp_path, chunk_strategy="semantic", chunk_overlap=0), FakeLLM())

    with pytest.raises(ValueError, match="requires an embedder"):
        parser._split_text("One topic sentence. A second topic sentence.")


def test_punctuation_chunking_supports_ascii_unicode_and_repeated_delimiters(
    tmp_path: Path,
) -> None:
    parser = PaperParser(
        _settings(tmp_path, chunk_strategy="punctuation", chunk_tokens=100, chunk_overlap=0),
        FakeLLM(),
    )
    text = "First claim;  Second detail。\n\nThird result!\nFourth question?   "

    chunks = parser._split_text(text)

    assert chunks == ["First claim;", "Second detail。", "Third result!", "Fourth question?"]
    assert all(chunk.strip() and chunk == chunk.strip() for chunk in chunks)


def test_punctuation_chunking_keeps_text_without_a_delimiter(tmp_path: Path) -> None:
    parser = PaperParser(
        _settings(tmp_path, chunk_strategy="punctuation", chunk_tokens=100, chunk_overlap=0),
        FakeLLM(),
    )

    assert parser._split_text("one uninterrupted segment") == ["one uninterrupted segment"]


@pytest.mark.asyncio
async def test_pymupdf_fallback_is_fail_closed_and_keeps_intro_subsections(
    tmp_path: Path,
) -> None:
    pdf_path = tmp_path / "fallback.pdf"
    _write_text_pdf(
        pdf_path,
        "\n".join(
            [
                "A Paper Title",
                "Abstract",
                "ABSTRACT_FALLBACK_TOKEN summarizes the method.",
                "Keywords: retrieval, graph",
                "1 Introduction",
                "INTRO_FALLBACK_TOKEN motivates the problem.",
                "1.1 Motivation",
                "INTRO_SUBSECTION_TOKEN remains part of the introduction.",
                "2 Methods",
                "METHOD_FALLBACK_MUST_NOT_APPEAR",
            ]
        ),
    )

    chunks = await PaperParser(_settings(tmp_path), FakeLLM())._parse_pymupdf(
        "paper-fallback", pdf_path
    )

    indexed = " ".join(chunk.content for chunk in chunks)
    assert "ABSTRACT_FALLBACK_TOKEN" in indexed
    assert "INTRO_FALLBACK_TOKEN" in indexed
    assert "INTRO_SUBSECTION_TOKEN" in indexed
    assert "METHOD_FALLBACK_MUST_NOT_APPEAR" not in indexed
    assert {chunk.section_path for chunk in chunks} == {"Abstract", "1 Introduction"}


@pytest.mark.asyncio
async def test_pymupdf_fallback_supports_inline_target_headings(tmp_path: Path) -> None:
    pdf_path = tmp_path / "inline.pdf"
    _write_text_pdf(
        pdf_path,
        "\n".join(
            [
                "Abstract—INLINE_ABSTRACT_TOKEN explains the contribution.",
                "I. INTRODUCTION INLINE_INTRO_TOKEN introduces the task.",
                "II. METHODS INLINE_METHOD_MUST_NOT_APPEAR",
            ]
        ),
    )

    chunks = await PaperParser(_settings(tmp_path), FakeLLM())._parse_pymupdf(
        "paper-inline", pdf_path
    )

    indexed = " ".join(chunk.content for chunk in chunks)
    assert "INLINE_ABSTRACT_TOKEN" in indexed
    assert "INLINE_INTRO_TOKEN" in indexed
    assert "INLINE_METHOD_MUST_NOT_APPEAR" not in indexed


@pytest.mark.asyncio
async def test_pymupdf_fallback_rejects_pdf_without_target_sections(tmp_path: Path) -> None:
    pdf_path = tmp_path / "no-target.pdf"
    _write_text_pdf(pdf_path, "A Paper Title\n2 Methods\nOnly method content is available.")

    with pytest.raises(ValueError, match="no extractable Abstract or Introduction"):
        await PaperParser(_settings(tmp_path), FakeLLM())._parse_pymupdf(
            "paper-no-target", pdf_path
        )
