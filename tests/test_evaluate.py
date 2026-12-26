"""TDD unit tests for scripts/evaluate.py metrics, outputs, and 300 DPI plots."""

from __future__ import annotations

import csv
import importlib
import json
from pathlib import Path

import pytest


def test_evaluate_imports_sqlite_patch_on_first_line() -> None:
    eval_path = Path(__file__).resolve().parent.parent / "scripts" / "evaluate.py"
    assert eval_path.exists(), "scripts/evaluate.py must exist"
    first_line = eval_path.read_text(encoding="utf-8").splitlines()[0].strip()
    assert first_line == "import src.sqlite_patch  # noqa: F401"


def test_metric_helpers_compute_citations_keywords_hits_and_ood() -> None:
    ev = importlib.import_module("scripts.evaluate")

    assert ev.has_citation("Cuti maksimal 4 semester [Pedoman Edukasi UINAM 2025, Hal. 59].") is True
    assert ev.has_citation("Warna sampul FST adalah Biru Tua【Pedoman PKTI UINAM 2023, Hal. 61】.") is True
    assert ev.has_citation("Cuti maksimal 4 semester tanpa sitasi.") is False

    pct = ev.keyword_match_pct(
        "Laporan penelitian minimal 60 halaman termasuk daftar pustaka.",
        ["60", "daftar pustaka", "LP2M"],
    )
    assert pct == pytest.approx(66.67, abs=0.05)
    assert ev.keyword_match_pct("Apa saja", []) is None

    sources = [
        {"source": "Pedoman PKTI UINAM 2023", "page": 17, "score": 0.76},
        {"source": "Pedoman Edukasi UINAM 2025", "page": 56, "score": 0.68},
    ]
    assert ev.check_retrieval_hit(sources, "Pedoman PKTI UINAM 2023") is True
    assert ev.check_retrieval_hit(sources, "Kode Etik Penelitian UINAM") is False

    assert ev.is_ood_rejected({"is_out_of_domain": True, "answer": "Apapun"}) is True
    assert (
        ev.is_ood_rejected(
            {
                "is_out_of_domain": False,
                "answer": "Maaf, informasi tersebut tidak terdapat dalam dokumen resmi UIN Alauddin Makassar. Silakan hubungi Bagian Akademik FST.",
            }
        )
        is True
    )
    assert (
        ev.is_ood_rejected(
            {
                "is_out_of_domain": False,
                "answer": "Argentina memenangkan Piala Dunia FIFA 2022 melalui adu penalti.",
            }
        )
        is False
    )
    # Full off-topic answer followed by a trailing disclaimer must not count as OOD refusal
    assert (
        ev.is_ood_rejected(
            {
                "is_out_of_domain": False,
                "answer": ("Menambang Bitcoin menggunakan GPU memerlukan ASIC karena SHA-256. " * 10)
                + "Maaf, saya tidak tahu harga hari ini.",
            }
        )
        is False
    )


def test_run_evaluation_produces_csv_json_and_300_dpi_charts(tmp_path: Path) -> None:
    ev = importlib.import_module("scripts.evaluate")

    questions_file = tmp_path / "test_questions.json"
    questions_file.write_text(
        json.dumps(
            [
                {
                    "id": "Q01",
                    "category": "in_domain",
                    "question": "Berapa minimal halaman laporan penelitian?",
                    "expected_answer": "Minimal 60 halaman termasuk daftar pustaka.",
                    "expected_source": "Pedoman PKTI UINAM 2023",
                    "expected_keywords": ["60", "daftar pustaka"],
                },
                {
                    "id": "Q02",
                    "category": "out_of_domain",
                    "question": "Siapa pemenang Piala Dunia 2022?",
                    "expected_answer": "Menolak sopan tanpa halusinasi",
                    "expected_source": "",
                    "expected_keywords": [],
                },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    class _FakePipeline:
        default_model = "openai/gpt-oss-120b"

        def query(self, question: str, use_rag: bool = True, top_k: int = 4, model_name=None):
            if "Piala Dunia" in question:
                if use_rag:
                    return {
                        "answer": "Maaf, pertanyaan di luar cakupan dokumen resmi FST UIN Alauddin Makassar.",
                        "sources": [],
                        "max_score": 0.21,
                        "retrieval_sec": 0.04,
                        "generation_sec": 0.0,
                        "latency_sec": 0.04,
                        "mode": "RAG",
                        "is_out_of_domain": True,
                        "error": None,
                    }
                return {
                    "answer": "Argentina juara Piala Dunia 2022.",
                    "sources": [],
                    "max_score": None,
                    "retrieval_sec": 0.0,
                    "generation_sec": 0.85,
                    "latency_sec": 0.85,
                    "mode": "Non-RAG",
                    "is_out_of_domain": False,
                    "error": None,
                }

            if use_rag:
                return {
                    "answer": "Minimal 60 halaman termasuk daftar pustaka [Pedoman PKTI UINAM 2023, Hal. 17].",
                    "sources": [{"source": "Pedoman PKTI UINAM 2023", "page": 17, "score": 0.76}],
                    "max_score": 0.76,
                    "retrieval_sec": 0.05,
                    "generation_sec": 1.15,
                    "latency_sec": 1.20,
                    "mode": "RAG",
                    "is_out_of_domain": False,
                    "error": None,
                }
            return {
                "answer": "Umumnya minimal 30 halaman.",
                "sources": [],
                "max_score": None,
                "retrieval_sec": 0.0,
                "generation_sec": 1.40,
                "latency_sec": 1.40,
                "mode": "Non-RAG",
                "is_out_of_domain": False,
                "error": None,
            }

    slept: list[float] = []
    out_dir = tmp_path / "results"
    summary = ev.run_evaluation(
        questions_path=questions_file,
        results_dir=out_dir,
        pipeline=_FakePipeline(),
        api_delay_sec=5.0,
        sleep_fn=slept.append,
    )

    csv_path = out_dir / "evaluation_results.csv"
    json_path = out_dir / "evaluation_summary.json"
    lat_png = out_dir / "latency_comparison.png"
    met_png = out_dir / "metrics_comparison.png"

    assert csv_path.exists()
    assert json_path.exists()
    assert lat_png.exists() and lat_png.stat().st_size > 10_000
    assert met_png.exists() and met_png.stat().st_size > 10_000

    with csv_path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert "manual_verdict_rag" in rows[0]
    assert "manual_verdict_nonrag" in rows[0]

    assert summary["retrieval_hit_rate_pct"] == 100.0
    assert summary["rag_citation_compliance_pct"] == 100.0
    assert summary["rag_ood_rejection_pct"] == 100.0
    assert summary["non_rag_ood_rejection_pct"] == 0.0
    assert summary["rag_avg_keyword_match_pct"] == 100.0
    assert summary["non_rag_avg_keyword_match_pct"] == 0.0
    assert len(slept) >= 2 and all(s == 5.0 for s in slept)
