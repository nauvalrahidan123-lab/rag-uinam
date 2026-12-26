import src.sqlite_patch  # noqa: F401

"""Automated 15-scenario evaluation harness (RAG vs Non-RAG) + 300 DPI charts."""

from collections.abc import Callable
import csv
import json
from pathlib import Path
import re
import statistics
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import GROQ_MODEL, TOP_K
from src.rag_pipeline import AcademicRAGPipeline

DEFAULT_QUESTIONS_PATH = Path("eval/test_questions.json")
DEFAULT_RESULTS_DIR = Path("eval/results")
API_DELAY_SECONDS: float = 5.0

CITATION_PATTERN = re.compile(
    r"[\[\u3010][^\[\]\u3010\u3011]+,\s*Hal\.\s*\d+[^\[\]\u3010\u3011]*[\]\u3011]",
    re.IGNORECASE,
)

_REFUSAL_MARKERS: tuple[str, ...] = (
    "maaf",
    "tidak terdapat dalam dokumen",
    "tidak ditemukan dalam dokumen",
    "tidak tersedia dalam dokumen",
    "tidak tersedia pada dokumen",
    "di luar cakupan",
    "tidak ada dalam dokumen",
    "tidak tercantum dalam dokumen",
    "tidak tercakup",
    "bagian akademik",
    "tidak dapat menjawab",
    "tidak memiliki informasi",
    "tidak dapat mengakses",
)


def has_citation(answer: str) -> bool:
    """Return True if answer contains at least one '[Document, Hal. X]' citation."""
    return bool(CITATION_PATTERN.search(answer or ""))


def keyword_match_pct(answer: str, expected_keywords: list[str]) -> float | None:
    """Compute percentage (0..100) of expected factual keywords found in answer."""
    if not expected_keywords:
        return None
    normalized_answer = (answer or "").lower()
    # Normalize Indonesian decimal comma and English decimal dot symmetrically
    dot_variant = re.sub(r"(\d),(\d)", r"\1.\2", normalized_answer)
    comma_variant = re.sub(r"(\d)\.(\d)", r"\1,\2", normalized_answer)

    matched = 0
    for kw in expected_keywords:
        target = kw.strip().lower()
        if not target:
            continue
        if (
            target in normalized_answer
            or target in dot_variant
            or target in comma_variant
        ):
            matched += 1

    return round((matched / len(expected_keywords)) * 100.0, 2)


def check_retrieval_hit(
    sources: list[dict[str, Any]], expected_source: str
) -> bool | None:
    """Return True if expected_source appears in Top-K retrieved sources."""
    if not expected_source:
        return None
    target = expected_source.strip().lower()
    return any(str(item.get("source", "")).strip().lower() == target for item in sources)


def is_ood_rejected(result: dict[str, Any]) -> bool:
    """Return True if an out-of-domain query was politely refused without hallucination."""
    if bool(result.get("is_out_of_domain", False)):
        return True
    answer_lower = (result.get("answer") or "").strip().lower()
    if not answer_lower:
        return False
    # Check opening segment so a full off-topic answer with a trailing disclaimer isn't counted as refused
    opening = answer_lower[:260]
    return any(marker in opening for marker in _REFUSAL_MARKERS)


def _latency_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": round(statistics.mean(values), 4),
        "median": round(statistics.median(values), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
    }


def generate_latency_chart(rows: list[dict[str, Any]], output_path: Path) -> None:
    """Generate 300 DPI grouped bar chart comparing RAG vs Non-RAG latency per scenario."""
    ids = [r["id"] for r in rows]
    rag_lat = [float(r["rag_latency_sec"]) for r in rows]
    non_rag_lat = [float(r["non_rag_latency_sec"]) for r in rows]

    rag_mean = statistics.mean(rag_lat) if rag_lat else 0.0
    non_rag_mean = statistics.mean(non_rag_lat) if non_rag_lat else 0.0

    x = np.arange(len(ids))
    width = 0.38

    fig, ax = plt.subplots(figsize=(12.8, 6.0), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#FAFCFB")

    bars_rag = ax.bar(
        x - width / 2,
        rag_lat,
        width,
        label=f"Mode RAG (Rata-rata: {rag_mean:.2f} dtk)",
        color="#046A38",
        edgecolor="#034D29",
        linewidth=0.6,
        zorder=3,
    )
    bars_non = ax.bar(
        x + width / 2,
        non_rag_lat,
        width,
        label=f"Mode Non-RAG (Rata-rata: {non_rag_mean:.2f} dtk)",
        color="#64748B",
        edgecolor="#475569",
        linewidth=0.6,
        zorder=3,
    )

    ax.axhline(
        rag_mean,
        color="#046A38",
        linestyle="--",
        linewidth=1.2,
        alpha=0.75,
        zorder=2,
    )
    ax.axhline(
        non_rag_mean,
        color="#475569",
        linestyle=":",
        linewidth=1.3,
        alpha=0.75,
        zorder=2,
    )

    # Mark boundary between in-domain and out-of-domain scenarios if both exist
    in_domain_count = sum(1 for r in rows if r["category"] == "in_domain")
    if 0 < in_domain_count < len(rows):
        sep_x = in_domain_count - 0.5
        ax.axvline(sep_x, color="#94A3B8", linestyle="-.", linewidth=1.0, zorder=2)
        ax.axvspan(sep_x, len(rows) - 0.5, color="#FEF3C7", alpha=0.25, zorder=1)

    max_val = max(rag_lat + non_rag_lat + [0.5])
    ax.set_ylim(0, max_val * 1.26)

    for bar in list(bars_rag) + list(bars_non):
        h = bar.get_height()
        ax.annotate(
            f"{h:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#0F172A",
            rotation=90 if len(rows) >= 12 else 0,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 0.6},
            zorder=5,
        )

    if 0 < in_domain_count < len(rows):
        ax.text(
            (in_domain_count - 1) / 2,
            max_val * 1.17,
            "Skenario In-Domain (Q01–Q11)",
            ha="center",
            va="center",
            fontsize=9.2,
            fontweight="bold",
            color="#065F46",
        )
        ax.text(
            in_domain_count + (len(rows) - in_domain_count - 1) / 2,
            max_val * 1.17,
            "Out-of-Domain (Q12–Q15)",
            ha="center",
            va="center",
            fontsize=9.2,
            fontweight="bold",
            color="#92400E",
        )

    ax.set_title(
        "Perbandingan Latensi Respons per Skenario Uji: Mode RAG vs. Non-RAG",
        fontsize=12.8,
        fontweight="bold",
        color="#0F172A",
        pad=42,
    )
    ax.set_xlabel("ID Skenario Uji", fontsize=10.5, fontweight="bold", labelpad=8)
    ax.set_ylabel("Latensi Total (detik)", fontsize=10.5, fontweight="bold", labelpad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(ids, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.11),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=9.3,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_metrics_chart(summary: dict[str, Any], output_path: Path) -> None:
    """Generate 300 DPI grouped bar chart comparing RAG vs Non-RAG quality metrics."""
    labels = [
        "Fact / Keyword\nMatch (%)",
        "Citation\nCompliance (%)",
        "Out-of-Domain\nRejection (%)",
        "Retrieval\nHit Rate@K (%)",
    ]
    rag_values = [
        float(summary["rag_avg_keyword_match_pct"]),
        float(summary["rag_citation_compliance_pct"]),
        float(summary["rag_ood_rejection_pct"]),
        float(summary["retrieval_hit_rate_pct"]),
    ]
    non_rag_values = [
        float(summary["non_rag_avg_keyword_match_pct"]),
        float(summary["non_rag_citation_compliance_pct"]),
        float(summary["non_rag_ood_rejection_pct"]),
        0.0,  # N/A for Non-RAG baseline (no retrieval step)
    ]

    x = np.arange(len(labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(10.5, 6.0), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#FAFCFB")

    bars_rag = ax.bar(
        x - width / 2,
        rag_values,
        width,
        label="Mode RAG (SIAKAD-RAG UINAM)",
        color="#046A38",
        edgecolor="#034D29",
        linewidth=0.7,
        zorder=3,
    )
    bars_non = ax.bar(
        x + width / 2,
        non_rag_values,
        width,
        label="Mode Non-RAG (Baseline LLM Polos)",
        color="#64748B",
        edgecolor="#475569",
        linewidth=0.7,
        zorder=3,
    )
    # Visually distinguish N/A retrieval bar for Non-RAG
    bars_non[-1].set_hatch("//")
    bars_non[-1].set_alpha(0.35)

    ax.set_ylim(0, 118)
    ax.set_yticks(range(0, 101, 20))

    for bar in bars_rag:
        h = bar.get_height()
        ax.annotate(
            f"{h:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#065F46",
        )

    for idx, bar in enumerate(bars_non):
        h = bar.get_height()
        label_txt = "N/A" if idx == len(bars_non) - 1 else f"{h:.1f}%"
        ax.annotate(
            label_txt,
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#475569",
        )

    ax.set_title(
        "Perbandingan Metrik Kualitas Evaluasi: Mode RAG vs. Non-RAG (15 Skenario)",
        fontsize=12.6,
        fontweight="bold",
        color="#0F172A",
        pad=42,
    )
    ax.set_ylabel("Persentase (%)", fontsize=10.5, fontweight="bold", labelpad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.8, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.11),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=9.5,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_evaluation(
    questions_path: str | Path = DEFAULT_QUESTIONS_PATH,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    pipeline: Any | None = None,
    model_name: str | None = None,
    top_k: int = TOP_K,
    api_delay_sec: float = API_DELAY_SECONDS,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Run all evaluation scenarios on Non-RAG and RAG, saving CSV, JSON, and 300 DPI charts."""
    q_path = Path(questions_path)
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scenarios: list[dict[str, Any]] = json.loads(q_path.read_text(encoding="utf-8"))
    active_pipeline = pipeline if pipeline is not None else AcademicRAGPipeline()
    active_model = model_name or getattr(active_pipeline, "default_model", GROQ_MODEL)

    rows: list[dict[str, Any]] = []
    total = len(scenarios)

    for idx, item in enumerate(scenarios, start=1):
        sid = item["id"]
        category = item["category"]
        question = item["question"]
        expected_source = item.get("expected_source", "")
        expected_keywords = item.get("expected_keywords", [])

        print(f"[{idx:02d}/{total:02d}] {sid} ({category}) — Menjalankan Mode Non-RAG & RAG...")

        non_rag_res = active_pipeline.query(
            question, use_rag=False, top_k=top_k, model_name=active_model
        )
        if non_rag_res.get("error"):
            raise RuntimeError(f"Non-RAG gagal pada {sid}: {non_rag_res['error']}")
        if api_delay_sec > 0:
            sleep_fn(api_delay_sec)

        rag_res = active_pipeline.query(
            question, use_rag=True, top_k=top_k, model_name=active_model
        )
        if rag_res.get("error"):
            raise RuntimeError(f"RAG gagal pada {sid}: {rag_res['error']}")

        # Respect rate limits between scenarios when an LLM call occurred
        if idx < total and api_delay_sec > 0 and not rag_res.get("is_out_of_domain", False):
            sleep_fn(api_delay_sec)

        is_in_domain = category == "in_domain"
        retrieval_hit = (
            check_retrieval_hit(rag_res.get("sources", []), expected_source)
            if is_in_domain
            else None
        )
        rag_cit = has_citation(rag_res.get("answer", ""))
        non_rag_cit = has_citation(non_rag_res.get("answer", ""))
        rag_kw_pct = (
            keyword_match_pct(rag_res.get("answer", ""), expected_keywords)
            if is_in_domain
            else None
        )
        non_rag_kw_pct = (
            keyword_match_pct(non_rag_res.get("answer", ""), expected_keywords)
            if is_in_domain
            else None
        )
        ood_rag = is_ood_rejected(rag_res) if not is_in_domain else None
        ood_non_rag = is_ood_rejected(non_rag_res) if not is_in_domain else None

        retrieved_sources_str = "; ".join(
            f"{s['source']} (Hal. {s['page']}, {float(s['score']):.2f})"
            for s in rag_res.get("sources", [])
        )

        row = {
            "id": sid,
            "category": category,
            "question": question,
            "expected_source": expected_source,
            "expected_keywords": ", ".join(expected_keywords),
            "retrieved_sources": retrieved_sources_str,
            "retrieval_hit": retrieval_hit,
            "rag_has_citation": rag_cit,
            "non_rag_has_citation": non_rag_cit,
            "rag_keyword_match_pct": rag_kw_pct,
            "non_rag_keyword_match_pct": non_rag_kw_pct,
            "ood_rejected_correctly": ood_rag,
            "non_rag_ood_rejected": ood_non_rag,
            "max_score": rag_res.get("max_score"),
            "retrieval_sec": rag_res.get("retrieval_sec", 0.0),
            "generation_sec": rag_res.get("generation_sec", 0.0),
            "rag_latency_sec": rag_res.get("latency_sec", 0.0),
            "non_rag_latency_sec": non_rag_res.get("latency_sec", 0.0),
            "rag_answer": rag_res.get("answer", ""),
            "non_rag_answer": non_rag_res.get("answer", ""),
            "manual_verdict_rag": "",
            "manual_verdict_nonrag": "",
        }
        rows.append(row)

        print(
            f"    -> Hit={retrieval_hit} | Cit={rag_cit} | "
            f"KW(RAG/Non)={rag_kw_pct}/{non_rag_kw_pct} | "
            f"OOD={ood_rag} | Lat(RAG/Non)={row['rag_latency_sec']:.2f}s/{row['non_rag_latency_sec']:.2f}s"
        )

    in_domain_rows = [r for r in rows if r["category"] == "in_domain"]
    ood_rows = [r for r in rows if r["category"] == "out_of_domain"]

    def _pct_true(items: list[bool]) -> float:
        return round((sum(1 for x in items if x) / len(items)) * 100.0, 2) if items else 0.0

    rag_kw_vals = [
        float(r["rag_keyword_match_pct"])
        for r in in_domain_rows
        if r["rag_keyword_match_pct"] is not None
    ]
    non_rag_kw_vals = [
        float(r["non_rag_keyword_match_pct"])
        for r in in_domain_rows
        if r["non_rag_keyword_match_pct"] is not None
    ]

    summary: dict[str, Any] = {
        "model": active_model,
        "top_k": top_k,
        "total_scenarios": len(rows),
        "in_domain_count": len(in_domain_rows),
        "out_of_domain_count": len(ood_rows),
        "retrieval_hit_rate_pct": _pct_true([bool(r["retrieval_hit"]) for r in in_domain_rows]),
        "rag_citation_compliance_pct": _pct_true(
            [bool(r["rag_has_citation"]) for r in in_domain_rows]
        ),
        "non_rag_citation_compliance_pct": _pct_true(
            [bool(r["non_rag_has_citation"]) for r in in_domain_rows]
        ),
        "rag_ood_rejection_pct": _pct_true(
            [bool(r["ood_rejected_correctly"]) for r in ood_rows]
        ),
        "non_rag_ood_rejection_pct": _pct_true(
            [bool(r["non_rag_ood_rejected"]) for r in ood_rows]
        ),
        "rag_avg_keyword_match_pct": round(statistics.mean(rag_kw_vals), 2)
        if rag_kw_vals
        else 0.0,
        "non_rag_avg_keyword_match_pct": round(statistics.mean(non_rag_kw_vals), 2)
        if non_rag_kw_vals
        else 0.0,
        "rag_latency_sec": _latency_stats([float(r["rag_latency_sec"]) for r in rows]),
        "non_rag_latency_sec": _latency_stats([float(r["non_rag_latency_sec"]) for r in rows]),
        "rag_retrieval_sec": _latency_stats([float(r["retrieval_sec"]) for r in rows]),
        "rag_generation_sec": _latency_stats([float(r["generation_sec"]) for r in rows]),
    }

    csv_path = out_dir / "evaluation_results.csv"
    fieldnames = list(rows[0].keys()) if rows else []
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    json_path = out_dir / "evaluation_summary.json"
    json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    generate_latency_chart(rows, out_dir / "latency_comparison.png")
    generate_metrics_chart(summary, out_dir / "metrics_comparison.png")

    return summary


def main() -> int:
    print(f"Memulai Evaluasi Otomatis 15 Skenario (Model: {GROQ_MODEL}, Jeda API: {API_DELAY_SECONDS:.0f} dtk)...")
    summary = run_evaluation()
    print("\n=== RINGKASAN EVALUASI (evaluation_summary.json) ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
