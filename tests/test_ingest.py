"""Tests for idempotent Cosine ChromaDB ingestion pipeline (src/ingest.py)."""

from __future__ import annotations

from pathlib import Path

from langchain_core.embeddings import Embeddings

from tests.test_phase1_core import _write_minimal_pdf


class _TinyDeterministicEmbeddings(Embeddings):
    """Lightweight deterministic 8-dim embeddings for fast ChromaDB integration tests."""

    def _encode(self, text: str) -> list[float]:
        vec = [0.0] * 8
        for idx, ch in enumerate(text.encode("utf-8")):
            vec[idx % 8] += float(ch)
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


def test_clean_text_normalizes_whitespace_and_newlines() -> None:
    from src.ingest import clean_text

    raw = "Pasal   1\t\tKetentuan Umum\r\n\r\n\r\n\r\nAyat  (1)   berlaku   di FST.  \n   \nAyat (2)."
    cleaned = clean_text(raw)
    assert cleaned == "Pasal 1 Ketentuan Umum\n\nAyat (1) berlaku di FST.\n\nAyat (2)."


def test_ingest_is_idempotent_sets_1_indexed_page_labels_and_cosine_space(
    tmp_path: Path,
) -> None:
    from langchain_chroma import Chroma
    from src.ingest import ingest_pdfs

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    chroma_dir = tmp_path / "chroma_db"

    # Pre-create stale directory & marker file to prove idempotent reset removes it
    chroma_dir.mkdir()
    stale_marker = chroma_dir / "stale_marker.txt"
    stale_marker.write_text("old-index")

    page1 = "Pasal 38 Beban dan Masa Studi program sarjana UIN Alauddin Makassar. " * 15
    page2 = "Pasal 72 Penulisan Skripsi di Fakultas Sains dan Teknologi UINAM. " * 15
    _write_minimal_pdf(data_dir / "01_pedoman_edukasi_uinam_2025.pdf", [page1, page2])

    embeddings = _TinyDeterministicEmbeddings()

    first_summary = ingest_pdfs(
        data_dir=data_dir,
        chroma_dir=chroma_dir,
        embeddings=embeddings,
    )
    assert not stale_marker.exists()
    assert first_summary.total_files == 1
    assert first_summary.total_pages == 2
    assert first_summary.total_chunks >= 2

    # Run a second time: chunk count must remain identical (no duplicates)
    second_summary = ingest_pdfs(
        data_dir=data_dir,
        chroma_dir=chroma_dir,
        embeddings=embeddings,
    )
    assert second_summary.total_chunks == first_summary.total_chunks

    # Inspect persisted ChromaDB collection directly
    db = Chroma(
        persist_directory=str(chroma_dir),
        embedding_function=embeddings,
    )
    stored = db.get(include=["metadatas"])
    assert len(stored["ids"]) == first_summary.total_chunks
    assert db._collection.metadata.get("hnsw:space") == "cosine"

    sources = {m["source"] for m in stored["metadatas"]}
    pages = {m["page"] for m in stored["metadatas"]}
    assert sources == {"Pedoman Edukasi UINAM 2025"}
    assert pages == {1, 2}
