import src.sqlite_patch  # noqa: F401

"""Idempotent PDF ingestion pipeline into persistent Cosine ChromaDB."""

from dataclasses import dataclass
from pathlib import Path
import re
import shutil

from chromadb.api.client import SharedSystemClient
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import (
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DATA_DIR,
    EMBEDDING_MODEL,
    get_document_label,
)


@dataclass(frozen=True)
class IngestSummary:
    """Summary metrics produced by an ingestion run."""

    total_files: int
    total_pages: int
    total_chunks: int
    chroma_size_mb: float
    per_file_stats: dict[str, dict[str, int]]


def clean_text(text: str) -> str:
    """Normalize PDF-extracted text by collapsing excessive spaces and blank lines."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in normalized.split("\n")]
    joined = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", joined).strip()


def _directory_size_mb(path: Path) -> float:
    """Compute total directory size in megabytes."""
    if not path.exists():
        return 0.0
    total_bytes = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return total_bytes / (1024 * 1024)


def _clear_chroma_cache() -> None:
    """Stop and clear ChromaDB in-memory system clients so SQLite handles flush cleanly."""
    for system in list(SharedSystemClient._identifier_to_system.values()):
        try:
            system.stop()
        except Exception:
            pass
    SharedSystemClient.clear_system_cache()


def _reset_chroma_directory(target_dir: Path) -> None:
    """Close cached ChromaDB handles cleanly before deleting the persistent folder."""
    _clear_chroma_cache()
    if target_dir.exists():
        shutil.rmtree(target_dir)


def build_embeddings() -> HuggingFaceEmbeddings:
    """Instantiate CPU-only multilingual sentence-transformers embeddings."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
    )


def ingest_pdfs(
    data_dir: str | Path = DATA_DIR,
    chroma_dir: str | Path = CHROMA_DIR,
    embeddings: Embeddings | None = None,
) -> IngestSummary:
    """Reset chroma_dir, parse and chunk PDFs in data_dir, and persist to Cosine ChromaDB."""
    source_dir = Path(data_dir)
    target_dir = Path(chroma_dir)

    pdf_files = sorted(source_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"Tidak ditemukan file PDF di '{source_dir}'.")

    # Idempotent reset: close cached SQLite handles and remove stale vector store
    _reset_chroma_directory(target_dir)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks: list[Document] = []
    per_file_stats: dict[str, dict[str, int]] = {}
    total_pages = 0

    for pdf_path in pdf_files:
        loader = PyPDFLoader(str(pdf_path))
        raw_pages = loader.load()
        label = get_document_label(pdf_path)

        cleaned_docs: list[Document] = []
        for idx, doc in enumerate(raw_pages):
            cleaned = clean_text(doc.page_content)
            if not cleaned:
                continue
            raw_page = doc.metadata.get("page", idx)
            page_number = int(raw_page) + 1
            cleaned_docs.append(
                Document(
                    page_content=cleaned,
                    metadata={
                        "source": label,
                        "page": page_number,
                        "file_name": pdf_path.name,
                    },
                )
            )

        file_chunks = splitter.split_documents(cleaned_docs)
        all_chunks.extend(file_chunks)
        total_pages += len(raw_pages)
        per_file_stats[pdf_path.name] = {
            "pages": len(raw_pages),
            "chunks": len(file_chunks),
        }

    if not all_chunks:
        raise ValueError("Tidak ada teks yang berhasil diekstrak dari PDF untuk di-ingest.")

    embedder = build_embeddings() if embeddings is None else embeddings

    Chroma.from_documents(
        documents=all_chunks,
        embedding=embedder,
        persist_directory=str(target_dir),
        collection_metadata={"hnsw:space": "cosine"},
    )
    # Flush SQLite WAL and release handles cleanly before size check or subsequent opens
    _clear_chroma_cache()

    chroma_size_mb = _directory_size_mb(target_dir)
    return IngestSummary(
        total_files=len(pdf_files),
        total_pages=total_pages,
        total_chunks=len(all_chunks),
        chroma_size_mb=chroma_size_mb,
        per_file_stats=per_file_stats,
    )


def main() -> int:
    """CLI entrypoint for Phase 1 ingestion."""
    print(f"Memulai ingest idempoten dari '{DATA_DIR}/' ke '{CHROMA_DIR}/' ...")
    summary = ingest_pdfs()

    print("\n" + "=" * 76)
    print(f"{'File PDF':<48} {'Halaman':>10} {'Chunk':>10}")
    print("-" * 76)
    for filename, stats in summary.per_file_stats.items():
        print(f"{filename:<48} {stats['pages']:>10,} {stats['chunks']:>10,}")
    print("-" * 76)
    print(f"{'TOTAL':<48} {summary.total_pages:>10,} {summary.total_chunks:>10,}")
    print("=" * 76)
    print(f"Ukuran folder '{CHROMA_DIR}/': {summary.chroma_size_mb:.2f} MB")
    if summary.chroma_size_mb < 50.0:
        print("Kebijakan PRD: < 50 MB -> chroma_db/ BOLEH dikomit ke GitHub.")
    else:
        print("Kebijakan PRD: >= 50 MB -> tambahkan chroma_db/ ke .gitignore.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
