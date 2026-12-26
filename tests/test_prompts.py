"""TDD unit tests for src/prompts.py."""

from __future__ import annotations

from langchain_core.documents import Document


def test_rag_system_prompt_enforces_grounding_citations_and_negative_constraint() -> None:
    from src.prompts import RAG_SYSTEM_PROMPT

    lower = RAG_SYSTEM_PROMPT.lower()
    assert "hanya" in lower
    assert "konteks" in lower
    assert "[nama dokumen, hal. x]" in lower
    assert "fst" in lower or "fakultas sains dan teknologi" in lower
    assert "uin alauddin makassar" in lower


def test_non_rag_system_prompt_is_defined_in_indonesian() -> None:
    from src.prompts import NON_RAG_SYSTEM_PROMPT

    assert isinstance(NON_RAG_SYSTEM_PROMPT, str)
    assert len(NON_RAG_SYSTEM_PROMPT.strip()) >= 30
    assert "bahasa indonesia" in NON_RAG_SYSTEM_PROMPT.lower()


def test_format_context_uses_required_source_and_page_headers() -> None:
    from src.prompts import format_context

    docs = [
        Document(
            page_content="Cuti akademik maksimal 2 semester.",
            metadata={"source": "Pedoman Edukasi UINAM 2025", "page": 29},
        ),
        Document(
            page_content="Skripsi adalah karya tulis ilmiah program sarjana.",
            metadata={"source": "Pedoman PKTI UINAM 2023", "page": 17},
        ),
    ]

    formatted = format_context(docs)
    assert "[Sumber: Pedoman Edukasi UINAM 2025, Hal. 29]" in formatted
    assert "Cuti akademik maksimal 2 semester." in formatted
    assert "[Sumber: Pedoman PKTI UINAM 2023, Hal. 17]" in formatted
    assert "Skripsi adalah karya tulis ilmiah program sarjana." in formatted


def test_format_context_handles_empty_list_and_missing_metadata() -> None:
    from src.prompts import format_context

    assert format_context([]) == ""

    doc = Document(page_content="Isi tanpa metadata.", metadata={})
    formatted = format_context([doc])
    assert "[Sumber: Dokumen Tidak Diketahui, Hal. ?]" in formatted
    assert "Isi tanpa metadata." in formatted
