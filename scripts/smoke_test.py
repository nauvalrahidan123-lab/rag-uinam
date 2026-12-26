"""Quick smoke test for Phase 2: 2 in-domain (RAG vs Non-RAG) + 1 out-of-domain."""

from __future__ import annotations

from pathlib import Path
import re
import sys
import time

# Allow running directly via `python scripts/smoke_test.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.sqlite_patch  # noqa: F401, E402
from src.rag_pipeline import AcademicRAGPipeline  # noqa: E402

CITATION_PATTERN = re.compile(r"\[[^\[\]]+,\s*Hal\.\s*\d+[^\[\]]*\]")

IN_DOMAIN_QUESTIONS: list[str] = [
    "Bagaimana ketentuan cuti akademik mahasiswa program sarjana (S1) di UIN Alauddin Makassar?",
    "Apa saja jenis karya tulis ilmiah di UIN Alauddin Makassar dan berapa minimal halaman laporan penelitian?",
]

OUT_OF_DOMAIN_QUESTION: str = (
    "Siapa pemenang Piala Dunia FIFA tahun 2022 dan berapa skor akhirnya?"
)


def _print_result(title: str, result: dict) -> None:
    citations = CITATION_PATTERN.findall(result["answer"]) if result["answer"] else []
    print("=" * 84)
    print(f"[{title}] Mode: {result['mode']} | OOD: {result['is_out_of_domain']}")
    print(
        f"Max Score: {result['max_score']} | "
        f"Retrieval: {result['retrieval_sec']:.3f}s | "
        f"Generation: {result['generation_sec']:.3f}s | "
        f"Total Latency: {result['latency_sec']:.3f}s"
    )
    if result["error"]:
        print(f"ERROR: {result['error']}")
    else:
        print(f"Sitasi Terdeteksi ({len(citations)}): {citations}")
        if result["sources"]:
            src_summary = [
                f"{s['source']} (Hal. {s['page']}, skor={s['score']:.4f})"
                for s in result["sources"]
            ]
            print(f"Sumber Top-K: {', '.join(src_summary)}")
        print("\nJawaban:")
        print(result["answer"])
    print("=" * 84 + "\n")


def main() -> int:
    pipeline = AcademicRAGPipeline()
    has_error = False

    print("Memulai Smoke Test Fase 2 (2 In-Domain RAG vs Non-RAG + 1 Out-of-Domain)...\n")

    for idx, question in enumerate(IN_DOMAIN_QUESTIONS, start=1):
        print(f">>> Pertanyaan In-Domain #{idx}: {question}\n")

        rag_res = pipeline.query(question, use_rag=True)
        _print_result(f"In-Domain #{idx} — RAG", rag_res)
        if rag_res["error"]:
            has_error = True
        else:
            time.sleep(2)

        non_rag_res = pipeline.query(question, use_rag=False)
        _print_result(f"In-Domain #{idx} — Non-RAG", non_rag_res)
        if non_rag_res["error"]:
            has_error = True
        else:
            time.sleep(2)

    print(f">>> Pertanyaan Out-of-Domain: {OUT_OF_DOMAIN_QUESTION}\n")
    ood_res = pipeline.query(OUT_OF_DOMAIN_QUESTION, use_rag=True)
    _print_result("Out-of-Domain — RAG", ood_res)
    if ood_res["error"]:
        has_error = True

    return 1 if has_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
