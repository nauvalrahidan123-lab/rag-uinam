"""Phase 1 Gate: Verify all PDFs in data/ are text-extractable and under 50 MB."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

# Allow running directly via `python scripts/verify_pdfs.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pypdf import PdfReader

from src.config import DATA_DIR, MAX_PDF_SIZE_MB, MIN_PDF_TEXT_CHARS


@dataclass(frozen=True)
class PdfVerificationResult:
    """Verification summary for a single PDF document."""

    filename: str
    pages: int
    chars: int
    size_mb: float
    status: str
    reason: str = ""


def verify_pdf(
    pdf_path: Path,
    min_chars: int = MIN_PDF_TEXT_CHARS,
    max_size_mb: float = MAX_PDF_SIZE_MB,
) -> PdfVerificationResult:
    """Extract text via pypdf and evaluate PASS/FAIL status for one PDF."""
    size_mb = pdf_path.stat().st_size / (1024 * 1024)
    try:
        reader = PdfReader(str(pdf_path))
        pages = len(reader.pages)
        total_chars = sum(len((page.extract_text() or "").strip()) for page in reader.pages)
    except Exception as exc:  # pragma: no cover - corrupted PDF safeguard
        return PdfVerificationResult(
            filename=pdf_path.name,
            pages=0,
            chars=0,
            size_mb=size_mb,
            status="FAIL",
            reason=f"gagal membaca PDF: {exc}",
        )

    reasons: list[str] = []
    if size_mb >= max_size_mb:
        reasons.append(f"ukuran >= {max_size_mb:.0f} MB ({size_mb:.2f} MB)")
    if total_chars < min_chars:
        reasons.append(
            f"teks terekstrak < {min_chars} karakter ({total_chars} char; indikasi PDF scan)"
        )

    status = "FAIL" if reasons else "PASS"
    return PdfVerificationResult(
        filename=pdf_path.name,
        pages=pages,
        chars=total_chars,
        size_mb=size_mb,
        status=status,
        reason="; ".join(reasons),
    )


def verify_directory(
    data_dir: str | Path = DATA_DIR,
    min_chars: int = MIN_PDF_TEXT_CHARS,
    max_size_mb: float = MAX_PDF_SIZE_MB,
) -> tuple[list[PdfVerificationResult], bool]:
    """Verify all *.pdf files in ``data_dir``. Returns ``(results, all_passed)``."""
    directory = Path(data_dir)
    if not directory.exists():
        return [], False

    pdf_files = sorted(directory.glob("*.pdf"))
    if not pdf_files:
        return [], False

    results = [
        verify_pdf(pdf_path, min_chars=min_chars, max_size_mb=max_size_mb)
        for pdf_path in pdf_files
    ]
    all_passed = all(r.status == "PASS" for r in results)
    return results, all_passed


def main(data_dir: str | Path = DATA_DIR) -> int:
    """Run PDF verification and print a tabular report."""
    results, all_passed = verify_directory(data_dir)

    if not results:
        print(f"[FAIL] Tidak ditemukan file PDF di folder '{data_dir}'.")
        return 1

    print("=" * 88)
    print(f"{'File PDF':<48} {'Hal':>5} {'Karakter':>10} {'Ukuran':>9} {'Status':>8}")
    print("-" * 88)
    for res in results:
        print(
            f"{res.filename:<48} {res.pages:>5} {res.chars:>10,} "
            f"{res.size_mb:>6.2f} MB {res.status:>8}"
        )
        if res.reason:
            print(f"    -> Alasan FAIL: {res.reason}")
    print("=" * 88)

    if all_passed:
        print(f"RINGKASAN: SEMUA {len(results)} PDF PASS (siap untuk ingest).")
        return 0

    failed_count = sum(1 for r in results if r.status == "FAIL")
    print(f"RINGKASAN: {failed_count}/{len(results)} PDF FAIL. Hentikan proses ingest!")
    return 1


if __name__ == "__main__":
    target_dir = sys.argv[1] if len(sys.argv) > 1 else DATA_DIR
    raise SystemExit(main(target_dir))
