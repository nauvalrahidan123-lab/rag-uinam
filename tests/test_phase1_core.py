"""Tests for Phase 1 core modules: sqlite_patch, config, and verify_pdfs."""

from __future__ import annotations

import builtins
import importlib
import sys
from pathlib import Path
from types import ModuleType

import pytest


def _write_minimal_pdf(path: Path, pages_text: list[str]) -> None:
    """Create a minimal valid text-extractable PDF without extra dependencies."""
    objects: list[bytes] = []

    # 1: Catalog, 2: Pages, 3: Font, then per page: Page obj + Content stream obj
    num_pages = len(pages_text)
    page_obj_ids = [4 + 2 * i for i in range(num_pages)]
    kids_str = " ".join(f"{oid} 0 R" for oid in page_obj_ids)

    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids_str}] /Count {num_pages} >>\nendobj\n".encode()
    )
    objects.append(
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    )

    for idx, text in enumerate(pages_text):
        page_id = 4 + 2 * idx
        content_id = page_id + 1
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET\n".encode("latin-1")
        objects.append(
            (
                f"{page_id} 0 obj\n"
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>\n"
                f"endobj\n"
            ).encode()
        )
        objects.append(
            (
                f"{content_id} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode()
                + stream
                + b"endstream\nendobj\n"
            )
        )

    pdf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets:
        pdf.extend(f"{off:010d} 00000 n \n".encode())

    pdf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode()
    )
    path.write_bytes(bytes(pdf))


# --- src/sqlite_patch.py tests ---


def test_sqlite_patch_replaces_sqlite3_on_old_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.sqlite_patch as sqlite_patch

    fake_pysqlite3 = ModuleType("pysqlite3")
    monkeypatch.setitem(sys.modules, "pysqlite3", fake_pysqlite3)
    original_sqlite3 = sys.modules.get("sqlite3")
    try:
        patched = sqlite_patch.apply_sqlite_patch(
            platform="linux",
            sqlite_version_info=(3, 31, 1),
        )
        assert patched is True
        assert sys.modules["sqlite3"] is fake_pysqlite3
    finally:
        if original_sqlite3 is not None:
            sys.modules["sqlite3"] = original_sqlite3


def test_sqlite_patch_skips_when_sqlite_is_modern_on_linux() -> None:
    import src.sqlite_patch as sqlite_patch

    before = sys.modules["sqlite3"]
    patched = sqlite_patch.apply_sqlite_patch(
        platform="linux",
        sqlite_version_info=(3, 45, 0),
    )
    assert patched is False
    assert sys.modules["sqlite3"] is before


def test_sqlite_patch_skips_on_non_linux() -> None:
    import src.sqlite_patch as sqlite_patch

    before = sys.modules["sqlite3"]
    patched = sqlite_patch.apply_sqlite_patch(
        platform="win32",
        sqlite_version_info=(3, 31, 1),
    )
    assert patched is False
    assert sys.modules["sqlite3"] is before


def test_sqlite_patch_handles_missing_pysqlite3_gracefully(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.sqlite_patch as sqlite_patch

    monkeypatch.delitem(sys.modules, "pysqlite3", raising=False)
    real_import = builtins.__import__

    def fake_import(name: str, *args, **kwargs):
        if name == "pysqlite3":
            raise ImportError("No module named 'pysqlite3'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    patched = sqlite_patch.apply_sqlite_patch(
        platform="linux",
        sqlite_version_info=(3, 31, 1),
    )
    assert patched is False


# --- src/config.py tests ---


def test_config_exposes_prd_values_and_document_labels() -> None:
    import src.config as config

    assert config.GROQ_MODEL == "llama-3.3-70b-versatile"
    assert config.FALLBACK_GROQ_MODEL == "llama-3.1-8b-instant"
    assert (
        config.EMBEDDING_MODEL
        == "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    assert config.CHUNK_SIZE == 1000
    assert config.CHUNK_OVERLAP == 200
    assert config.TOP_K == 4
    assert config.TEMPERATURE == 0.1
    assert config.MAX_TOKENS == 1024
    assert config.RELEVANCE_THRESHOLD == 0.30
    assert config.MAX_QUERY_LENGTH == 500
    assert config.DATA_DIR == "data"
    assert config.CHROMA_DIR == "chroma_db"
    assert len(config.DOCUMENT_LABELS) == 4
    assert (
        config.get_document_label("data/01_pedoman_edukasi_uinam_2025.pdf")
        == "Pedoman Edukasi UINAM 2025"
    )
    assert (
        config.get_document_label(r"C:\Users\mhs\data\03_pedoman_pkti_uinam_2023.pdf")
        == "Pedoman PKTI UINAM 2023"
    )


# --- scripts/verify_pdfs.py tests ---


def test_verify_pdfs_passes_when_all_pdfs_have_sufficient_text(tmp_path: Path) -> None:
    verify_pdfs = importlib.import_module("scripts.verify_pdfs")

    text_body = "Pedoman akademik resmi UIN Alauddin Makassar. " * 20
    _write_minimal_pdf(tmp_path / "doc_ok.pdf", [text_body, text_body])

    results, all_passed = verify_pdfs.verify_directory(tmp_path)
    assert all_passed is True
    assert len(results) == 1
    assert results[0].filename == "doc_ok.pdf"
    assert results[0].pages == 2
    assert results[0].chars >= 500
    assert results[0].status == "PASS"


def test_verify_pdfs_fails_when_pdf_looks_like_scanned_image(tmp_path: Path) -> None:
    verify_pdfs = importlib.import_module("scripts.verify_pdfs")

    _write_minimal_pdf(tmp_path / "scan_only.pdf", ["   "])

    results, all_passed = verify_pdfs.verify_directory(tmp_path)
    assert all_passed is False
    assert len(results) == 1
    assert results[0].status == "FAIL"
    assert results[0].chars < 500


def test_verify_pdfs_fails_on_empty_directory(tmp_path: Path) -> None:
    verify_pdfs = importlib.import_module("scripts.verify_pdfs")

    results, all_passed = verify_pdfs.verify_directory(tmp_path)
    assert all_passed is False
    assert results == []
