"""TDD unit tests for src/rag_pipeline.py (AcademicRAGPipeline)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document


class _FakeVectorStore:
    """Controllable vector store double returning fixed (Document, score) pairs."""

    def __init__(self, results: list[tuple[Document, float]]) -> None:
        self._results = results
        self.calls: list[tuple[str, int]] = []

    def similarity_search_with_relevance_scores(
        self, query: str, k: int = 4
    ) -> list[tuple[Document, float]]:
        self.calls.append((query, k))
        return list(self._results[:k])


class _FakeRateLimitError(Exception):
    """Simulates a Groq HTTP 429 rate-limit exception."""

    status_code = 429


class _FakeLLM:
    """Controllable LLM double that returns responses or raises scripted exceptions."""

    def __init__(self, outcomes: list[str | Exception]) -> None:
        self._outcomes = list(outcomes)
        self.invocations: list[list] = []

    def invoke(self, messages: list):
        self.invocations.append(messages)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(content=outcome)


def test_query_rejects_empty_and_too_long_inputs() -> None:
    from src.rag_pipeline import AcademicRAGPipeline

    pipeline = AcademicRAGPipeline(
        api_key="gsk_test_key",
        vectorstore=_FakeVectorStore([]),
        llm_factory=lambda model, key: _FakeLLM([]),
    )

    empty_res = pipeline.query("    ")
    assert empty_res["error"] is not None
    assert "kosong" in empty_res["error"].lower()
    assert empty_res["mode"] == "RAG"

    long_res = pipeline.query("a" * 501)
    assert long_res["error"] is not None
    assert "500" in long_res["error"]


def test_query_returns_clean_error_when_api_key_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.rag_pipeline import AcademicRAGPipeline

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    pipeline = AcademicRAGPipeline(
        api_key="",
        vectorstore=_FakeVectorStore([]),
        llm_factory=lambda model, key: _FakeLLM([]),
    )

    res = pipeline.query("Bagaimana aturan cuti akademik?", use_rag=True)
    assert res["error"] is not None
    assert "GROQ_API_KEY" in res["error"]
    assert res["answer"] == ""


def test_query_returns_clean_error_when_chroma_dir_missing(tmp_path: Path) -> None:
    from src.rag_pipeline import AcademicRAGPipeline

    missing_dir = tmp_path / "no_chroma_here"
    pipeline = AcademicRAGPipeline(
        api_key="gsk_test_key",
        chroma_dir=missing_dir,
        llm_factory=lambda model, key: _FakeLLM([]),
    )

    res = pipeline.query("Bagaimana aturan cuti akademik?", use_rag=True)
    assert res["error"] is not None
    assert "chroma" in res["error"].lower()
    assert not missing_dir.exists()


def test_rag_out_of_domain_skips_llm_when_below_threshold() -> None:
    from src.rag_pipeline import AcademicRAGPipeline

    low_doc = Document(
        page_content="Ketentuan umum kampus.",
        metadata={"source": "Pedoman Edukasi UINAM 2025", "page": 1},
    )
    fake_llm = _FakeLLM(["Harusnya tidak pernah dipanggil"])
    pipeline = AcademicRAGPipeline(
        api_key="gsk_test_key",
        vectorstore=_FakeVectorStore([(low_doc, 0.18)]),
        llm_factory=lambda model, key: fake_llm,
    )

    res = pipeline.query("Siapa pemenang Piala Dunia 2022?", use_rag=True, top_k=4)
    assert res["error"] is None
    assert res["is_out_of_domain"] is True
    assert res["mode"] == "RAG"
    assert res["max_score"] == pytest.approx(0.18, abs=1e-4)
    assert res["generation_sec"] == 0.0
    assert res["sources"] == []
    assert "fst" in res["answer"].lower() or "akademik" in res["answer"].lower()
    assert len(fake_llm.invocations) == 0


def test_rag_in_domain_returns_grounded_answer_sources_and_timing() -> None:
    from src.rag_pipeline import AcademicRAGPipeline

    doc = Document(
        page_content="Mahasiswa S1 dapat mengajukan cuti akademik maksimal 2 semester.",
        metadata={"source": "Pedoman Edukasi UINAM 2025", "page": 29},
    )
    fake_llm = _FakeLLM(
        [
            "Mahasiswa S1 dapat mengajukan cuti akademik maksimal 2 semester "
            "[Pedoman Edukasi UINAM 2025, Hal. 29]."
        ]
    )
    created_models: list[str] = []

    def llm_factory(model: str, key: str):
        created_models.append(model)
        return fake_llm

    pipeline = AcademicRAGPipeline(
        api_key="gsk_test_key",
        vectorstore=_FakeVectorStore([(doc, 0.75)]),
        llm_factory=llm_factory,
    )

    res = pipeline.query("Bagaimana aturan cuti akademik S1?", use_rag=True, top_k=4)
    assert res["error"] is None
    assert res["is_out_of_domain"] is False
    assert res["mode"] == "RAG"
    assert res["max_score"] == pytest.approx(0.75, abs=1e-4)
    assert "[Pedoman Edukasi UINAM 2025, Hal. 29]" in res["answer"]
    assert len(res["sources"]) == 1
    assert res["sources"][0]["source"] == "Pedoman Edukasi UINAM 2025"
    assert res["sources"][0]["page"] == 29
    assert res["retrieval_sec"] >= 0.0
    assert res["generation_sec"] >= 0.0
    assert res["latency_sec"] == pytest.approx(
        res["retrieval_sec"] + res["generation_sec"], abs=1e-3
    )
    assert created_models == ["llama-3.3-70b-versatile"]


def test_non_rag_mode_skips_retrieval_and_uses_selected_model() -> None:
    from src.rag_pipeline import AcademicRAGPipeline

    vs = _FakeVectorStore([])
    fake_llm = _FakeLLM(["Jawaban baseline Non-RAG."])
    created_models: list[str] = []

    def llm_factory(model: str, key: str):
        created_models.append(model)
        return fake_llm

    pipeline = AcademicRAGPipeline(
        api_key="gsk_test_key",
        vectorstore=vs,
        llm_factory=llm_factory,
    )

    res = pipeline.query(
        "Apa itu skripsi?",
        use_rag=False,
        model_name="llama-3.1-8b-instant",
    )
    assert res["error"] is None
    assert res["mode"] == "Non-RAG"
    assert res["sources"] == []
    assert res["max_score"] is None
    assert res["retrieval_sec"] == 0.0
    assert res["is_out_of_domain"] is False
    assert res["answer"] == "Jawaban baseline Non-RAG."
    assert vs.calls == []
    assert created_models == ["llama-3.1-8b-instant"]


def test_groq_429_retries_with_exponential_backoff_5_15_30() -> None:
    from src.rag_pipeline import AcademicRAGPipeline

    slept: list[float] = []
    fake_llm = _FakeLLM(
        [
            _FakeRateLimitError("Error code: 429 - rate limit exceeded"),
            _FakeRateLimitError("Error code: 429 - rate limit exceeded"),
            _FakeRateLimitError("Error code: 429 - rate limit exceeded"),
            "Berhasil setelah 3 kali retry.",
        ]
    )

    pipeline = AcademicRAGPipeline(
        api_key="gsk_test_key",
        vectorstore=_FakeVectorStore([]),
        llm_factory=lambda model, key: fake_llm,
        sleep_fn=slept.append,
    )

    res = pipeline.query("Apa itu KTI?", use_rag=False)
    assert res["error"] is None
    assert res["answer"] == "Berhasil setelah 3 kali retry."
    assert slept == [5, 15, 30]


def test_groq_non_429_error_fails_fast_without_retrying() -> None:
    from src.rag_pipeline import AcademicRAGPipeline

    slept: list[float] = []
    fake_llm = _FakeLLM([RuntimeError("Connection refused")])

    pipeline = AcademicRAGPipeline(
        api_key="gsk_test_key",
        vectorstore=_FakeVectorStore([]),
        llm_factory=lambda model, key: fake_llm,
        sleep_fn=slept.append,
    )

    res = pipeline.query("Apa itu KTI?", use_rag=False)
    assert res["error"] is not None
    assert "Connection refused" in res["error"]
    assert res["answer"] == ""
    assert slept == []
