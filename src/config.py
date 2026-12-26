"""Centralized configuration for SIAKAD-RAG UINAM."""

from __future__ import annotations

from pathlib import Path

# LLM Configuration (Groq API)
# Note: Updated from retired llama-3.3-70b-versatile / llama-3.1-8b-instant
# to active Groq catalog models verified via GET /openai/v1/models.
GROQ_MODEL: str = "openai/gpt-oss-120b"
FALLBACK_GROQ_MODEL: str = "openai/gpt-oss-20b"

# Embedding Configuration (Local CPU-only Sentence Transformers)
EMBEDDING_MODEL: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Chunking & Retrieval Parameters
CHUNK_SIZE: int = 1000
CHUNK_OVERLAP: int = 200
TOP_K: int = 4
TEMPERATURE: float = 0.1
MAX_TOKENS: int = 1024
RELEVANCE_THRESHOLD: float = 0.30
MAX_QUERY_LENGTH: int = 500

# Directory Paths
DATA_DIR: str = "data"
CHROMA_DIR: str = "chroma_db"

# Phase 1 Validation Gate Thresholds
MIN_PDF_TEXT_CHARS: int = 500
MAX_PDF_SIZE_MB: float = 50.0

# Mapping of PDF filenames (Path.name) to clean citation labels.
# Note: 04_kode_etik_penelitian_uinam.pdf replaces 04_pedoman_kti_fst_uinam.pdf
# because fis.fst.uin-alauddin.ac.id returned HTTP 522.
DOCUMENT_LABELS: dict[str, str] = {
    "01_pedoman_edukasi_uinam_2025.pdf": "Pedoman Edukasi UINAM 2025",
    "02_buku_pedoman_mahasiswa_uinam_2024.pdf": "Buku Pedoman Mahasiswa UINAM 2024",
    "03_pedoman_pkti_uinam_2023.pdf": "Pedoman PKTI UINAM 2023",
    "04_kode_etik_penelitian_uinam.pdf": "Kode Etik Penelitian UINAM",
}


def get_document_label(file_path: str | Path) -> str:
    """Return clean citation label for a PDF path, safe across Windows/Linux separators."""
    normalized_name = Path(str(file_path).replace("\\", "/")).name
    return DOCUMENT_LABELS.get(normalized_name, Path(normalized_name).stem)
