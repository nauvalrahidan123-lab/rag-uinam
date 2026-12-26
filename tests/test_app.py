"""TDD unit & headless Streamlit tests for app.py."""

from __future__ import annotations

from pathlib import Path

import pytest


def test_app_imports_sqlite_patch_on_first_line() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    assert app_path.exists(), "app.py must exist at repository root"
    first_line = app_path.read_text(encoding="utf-8").splitlines()[0].strip()
    assert first_line == "import src.sqlite_patch  # noqa: F401"


def test_get_groq_api_key_prefers_env_then_falls_back_to_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app

    monkeypatch.setattr(app, "load_dotenv", lambda *a, **kw: False)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_from_env_123")
    assert app.get_groq_api_key() == "gsk_from_env_123"

    # Empty env -> falls back to st.secrets
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(app.st, "secrets", {"GROQ_API_KEY": "gsk_from_secrets_456"})
    assert app.get_groq_api_key() == "gsk_from_secrets_456"

    # Placeholder value is treated as unset
    monkeypatch.setenv("GROQ_API_KEY", "gsk_your_api_key_here")
    monkeypatch.setattr(app.st, "secrets", {})
    assert app.get_groq_api_key() == ""


def test_get_groq_api_key_handles_missing_secrets_without_raising(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app

    class _ExplodingSecrets:
        def get(self, key: str, default=None):
            raise FileNotFoundError("No secrets.toml found")

    monkeypatch.setattr(app, "load_dotenv", lambda *a, **kw: False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(app.st, "secrets", _ExplodingSecrets())
    assert app.get_groq_api_key() == ""


def test_validate_question_enforces_non_empty_and_max_length() -> None:
    import app

    assert app.validate_question("") is not None
    assert app.validate_question("    \n\t  ") is not None
    assert app.validate_question("x" * 501) is not None
    assert app.validate_question("x" * 500) is None
    assert app.validate_question("Bagaimana aturan cuti akademik?") is None


def test_deduplicate_sources_keeps_unique_source_page_with_highest_score() -> None:
    import app

    raw_sources = [
        {
            "source": "Pedoman Edukasi UINAM 2025",
            "page": 59,
            "score": 0.71,
            "snippet": "Potongan pertama.",
        },
        {
            "source": "Pedoman Edukasi UINAM 2025",
            "page": 59,
            "score": 0.77,
            "snippet": "Potongan skor lebih tinggi.",
        },
        {
            "source": "Pedoman PKTI UINAM 2023",
            "page": 17,
            "score": 0.76,
            "snippet": "Laporan penelitian minimal 60 halaman.",
        },
    ]

    deduped = app.deduplicate_sources(raw_sources)
    assert len(deduped) == 2
    assert deduped[0]["source"] == "Pedoman Edukasi UINAM 2025"
    assert deduped[0]["page"] == 59
    assert deduped[0]["score"] == 0.77
    assert deduped[0]["snippet"] == "Potongan skor lebih tinggi."
    assert deduped[1]["source"] == "Pedoman PKTI UINAM 2023"
    assert deduped[1]["page"] == 17


def test_format_meta_badge_for_rag_ood_and_non_rag() -> None:
    import app

    rag_badge = app.format_meta_badge(
        {"mode": "RAG", "latency_sec": 1.324, "max_score": 0.7703, "is_out_of_domain": False}
    )
    assert "RAG" in rag_badge
    assert "1.32 dtk" in rag_badge
    assert "0.77" in rag_badge

    non_rag_badge = app.format_meta_badge(
        {"mode": "Non-RAG", "latency_sec": 1.771, "max_score": None, "is_out_of_domain": False}
    )
    assert non_rag_badge == "Non-RAG • 1.77 dtk"

    ood_badge = app.format_meta_badge(
        {"mode": "RAG", "latency_sec": 0.041, "max_score": 0.18, "is_out_of_domain": True}
    )
    assert "Di Luar Cakupan" in ood_badge
    assert "0.18" in ood_badge


def test_quick_prompts_has_three_in_domain_and_one_out_of_domain() -> None:
    import app

    assert len(app.QUICK_PROMPTS) == 4
    in_domain = [p for p in app.QUICK_PROMPTS if not p["is_ood"]]
    ood = [p for p in app.QUICK_PROMPTS if p["is_ood"]]
    assert len(in_domain) == 3
    assert len(ood) == 1
