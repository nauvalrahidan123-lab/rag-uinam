import src.sqlite_patch  # noqa: F401

"""SIAKAD-RAG UINAM — Streamlit Web UI (Single-Turn Grounded Q&A)."""

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import streamlit as st

from src.config import (
    CHROMA_DIR,
    DATA_DIR,
    DOCUMENT_LABELS,
    FALLBACK_GROQ_MODEL,
    GROQ_MODEL,
    MAX_QUERY_LENGTH,
    TOP_K,
)
from src.ingest import ingest_pdfs
from src.rag_pipeline import AcademicRAGPipeline

_PLACEHOLDER_KEYS: frozenset[str] = frozenset({"", "gsk_your_api_key_here"})

MODEL_OPTIONS: dict[str, str] = {
    f"{GROQ_MODEL} (Utama — Akurasi Tinggi)": GROQ_MODEL,
    f"{FALLBACK_GROQ_MODEL} (Fallback — Sangat Cepat)": FALLBACK_GROQ_MODEL,
}

QUICK_PROMPTS: list[dict[str, Any]] = [
    {
        "label": "Ketentuan Cuti Akademik S1",
        "question": "Bagaimana ketentuan cuti akademik mahasiswa program sarjana (S1) di UIN Alauddin Makassar?",
        "is_ood": False,
    },
    {
        "label": "Jenis KTI & Minimal Halaman",
        "question": "Apa saja jenis karya tulis ilmiah di UIN Alauddin Makassar dan berapa minimal halaman laporan penelitian?",
        "is_ood": False,
    },
    {
        "label": "Sanksi Pelanggaran Etika Penelitian",
        "question": "Apa saja bentuk pelanggaran penelitian dan sanksinya bagi mahasiswa di UIN Alauddin Makassar?",
        "is_ood": False,
    },
    {
        "label": "Uji Out-of-Domain (Piala Dunia)",
        "question": "Siapa pemenang Piala Dunia FIFA tahun 2022 dan berapa skor akhirnya?",
        "is_ood": True,
    },
]


def get_groq_api_key() -> str:
    """Safely read GROQ_API_KEY from .env/os.environ first, then st.secrets."""
    load_dotenv()

    env_key = (os.getenv("GROQ_API_KEY") or "").strip()
    if env_key and env_key not in _PLACEHOLDER_KEYS:
        return env_key

    try:
        secret_key = str(st.secrets.get("GROQ_API_KEY", "") or "").strip()
        if secret_key and secret_key not in _PLACEHOLDER_KEYS:
            return secret_key
    except Exception:
        # Local runs without .streamlit/secrets.toml raise StreamlitSecretNotFoundError
        pass

    return ""


def validate_question(question: str, max_length: int = MAX_QUERY_LENGTH) -> str | None:
    """Validate user input; return a friendly Indonesian warning or None if valid."""
    cleaned = (question or "").strip()
    if not cleaned:
        return "Pertanyaan tidak boleh kosong atau hanya berisi spasi. Silakan ketik pertanyaan Anda."
    if len(cleaned) > max_length:
        return (
            f"Pertanyaan terlalu panjang ({len(cleaned)} karakter). "
            f"Maksimal {max_length} karakter per pertanyaan."
        )
    return None


def deduplicate_sources(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate retrieved chunks by (source, page), keeping the highest relevance score."""
    unique: dict[tuple[str, Any], dict[str, Any]] = {}
    order: list[tuple[str, Any]] = []

    for item in sources:
        key = (str(item.get("source", "Dokumen Tidak Diketahui")), item.get("page", "?"))
        score = float(item.get("score", 0.0))
        if key not in unique:
            unique[key] = dict(item)
            order.append(key)
        elif score > float(unique[key].get("score", 0.0)):
            unique[key] = dict(item)

    return [unique[k] for k in order]


def format_meta_badge(result: dict[str, Any]) -> str:
    """Format compact mode, latency, and relevance score badge for assistant messages."""
    mode = str(result.get("mode", "RAG"))
    latency = float(result.get("latency_sec", 0.0))
    max_score = result.get("max_score")
    is_ood = bool(result.get("is_out_of_domain", False))

    if mode == "RAG":
        label = "RAG (Di Luar Cakupan)" if is_ood else "RAG"
        parts = [label, f"{latency:.2f} dtk"]
        if max_score is not None:
            parts.append(f"Skor: {float(max_score):.2f}")
        return " • ".join(parts)

    return f"Non-RAG • {latency:.2f} dtk"


@st.cache_resource(show_spinner="Menyiapkan model embedding & indeks ChromaDB...")
def load_pipeline(api_key: str) -> AcademicRAGPipeline:
    """Initialize and cache AcademicRAGPipeline; auto-build ChromaDB once if absent."""
    chroma_path = Path(CHROMA_DIR)
    if not chroma_path.exists() or not any(chroma_path.iterdir()):
        ingest_pdfs(data_dir=DATA_DIR, chroma_dir=CHROMA_DIR)

    return AcademicRAGPipeline(
        api_key=api_key,
        chroma_dir=CHROMA_DIR,
        default_model=GROQ_MODEL,
    )


def _inject_custom_styles() -> None:
    """Apply clean, legible emerald-green academic UINAM styling."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.75rem;
            padding-bottom: 2.5rem;
            max-width: 900px;
        }
        .uinam-header {
            background: linear-gradient(135deg, #046A38 0%, #064E3B 100%);
            color: #FFFFFF;
            padding: 1.4rem 1.6rem;
            border-radius: 12px;
            margin-bottom: 1.25rem;
            box-shadow: 0 4px 14px rgba(4, 106, 56, 0.14);
        }
        .uinam-header h1 {
            margin: 0 0 0.3rem 0;
            font-size: 1.65rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #FFFFFF;
        }
        .uinam-header p {
            margin: 0;
            font-size: 0.94rem;
            line-height: 1.5;
            color: #E2F5EB;
        }
        .uinam-scope-note {
            margin-top: 0.7rem;
            padding-top: 0.65rem;
            border-top: 1px solid rgba(255, 255, 255, 0.18);
            font-size: 0.83rem;
            color: #D1FAE5;
        }
        .meta-badge {
            display: inline-block;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.55rem;
            letter-spacing: 0.01em;
        }
        .meta-badge-rag {
            background-color: #E6F4EC;
            color: #065F46;
            border: 1px solid #B7E1CA;
        }
        .meta-badge-ood {
            background-color: #FEF3C7;
            color: #92400E;
            border: 1px solid #FDE68A;
        }
        .meta-badge-nonrag {
            background-color: #F1F5F9;
            color: #334155;
            border: 1px solid #CBD5E1;
        }
        .source-card {
            background-color: #F8FBF9;
            border-left: 3px solid #046A38;
            padding: 0.65rem 0.85rem;
            border-radius: 0 8px 8px 0;
            margin-bottom: 0.6rem;
            font-size: 0.86rem;
        }
        .source-title {
            font-weight: 600;
            color: #064E3B;
            margin-bottom: 0.25rem;
        }
        .source-snippet {
            color: #334155;
            line-height: 1.45;
            margin: 0;
        }
        .doc-list-item {
            font-size: 0.85rem;
            color: #1E293B;
            padding: 0.3rem 0;
            border-bottom: 1px solid #E2ECE6;
        }
        .doc-list-item:last-child {
            border-bottom: none;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_header() -> None:
    st.markdown(
        f"""
        <div class="uinam-header">
            <h1>SIAKAD-RAG UINAM</h1>
            <p>Asisten Layanan Informasi Akademik &amp; Karya Tulis Ilmiah — Fakultas Sains dan Teknologi (FST) UIN Alauddin Makassar</p>
            <div class="uinam-scope-note">
                Cakupan: <strong>{len(DOCUMENT_LABELS)} Dokumen Pedoman Resmi UINAM</strong> &nbsp;|&nbsp;
                Mode: <strong>Single-Turn Grounded Q&amp;A</strong> (setiap pertanyaan diproses mandiri untuk menjaga presisi sitasi &amp; mencegah <em>context drift</em>)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_assistant_message(msg: dict[str, Any]) -> None:
    """Render assistant message with mode/latency badge and deduplicated citations expander."""
    mode = msg.get("mode", "RAG")
    is_ood = bool(msg.get("is_out_of_domain", False))
    badge_text = msg.get("badge", "")

    if badge_text:
        if mode == "Non-RAG":
            badge_class = "meta-badge-nonrag"
        elif is_ood:
            badge_class = "meta-badge-ood"
        else:
            badge_class = "meta-badge-rag"
        st.markdown(
            f'<span class="meta-badge {badge_class}">{badge_text}</span>',
            unsafe_allow_html=True,
        )

    if msg.get("error"):
        st.warning(msg["error"])
        return

    st.markdown(msg.get("content", ""))

    sources = msg.get("sources") or []
    if mode == "RAG" and sources:
        with st.expander("Lihat Sumber & Kutipan Dokumen"):
            for idx, src in enumerate(sources, start=1):
                title = f"{idx}. {src['source']} — Hal. {src['page']} (Skor Cosine: {float(src['score']):.2f})"
                snippet = str(src.get("snippet", "")).replace("\n", " ").strip()
                if len(snippet) >= 295:
                    snippet += "..."
                st.markdown(
                    f"""
                    <div class="source-card">
                        <div class="source-title">{title}</div>
                        <p class="source-snippet">{snippet}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def _render_sidebar() -> tuple[bool, str, int]:
    """Render sidebar controls and return (use_rag, selected_model, top_k)."""
    with st.sidebar:
        st.markdown("### Pengaturan Sistem")

        mode_choice = st.radio(
            "Mode Inferensi",
            options=[
                "Mode RAG (Dengan Dokumen Resmi)",
                "Mode Non-RAG (LLM Polos)",
            ],
            index=0,
            help="Bandingkan jawaban berbasis 4 dokumen resmi UINAM (RAG) dengan LLM polos tanpa konteks dokumen (Non-RAG).",
        )
        use_rag = mode_choice.startswith("Mode RAG")

        selected_label = st.selectbox(
            "Model Groq LLM",
            options=list(MODEL_OPTIONS.keys()),
            index=0,
            help="Pilih model Groq aktif sesuai konfigurasi src/config.py.",
        )
        selected_model = MODEL_OPTIONS[selected_label]

        top_k = st.slider(
            "Jumlah Potongan Konteks (Top-K)",
            min_value=2,
            max_value=6,
            value=TOP_K,
            step=1,
            disabled=not use_rag,
            help="Jumlah potongan dokumen paling relevan yang diambil dari ChromaDB pada Mode RAG.",
        )

        st.divider()
        st.markdown("### Basis Pengetahuan Aktif")
        docs_html = "".join(
            f'<div class="doc-list-item">{idx}. {label}</div>'
            for idx, label in enumerate(DOCUMENT_LABELS.values(), start=1)
        )
        st.markdown(docs_html, unsafe_allow_html=True)

        st.divider()
        st.markdown("### Contoh Pertanyaan Cepat")
        for idx, item in enumerate(QUICK_PROMPTS):
            if st.button(
                item["label"],
                key=f"quick_prompt_{idx}",
                use_container_width=True,
            ):
                st.session_state["pending_prompt"] = item["question"]
                st.rerun()

        st.divider()
        if st.button("Hapus Riwayat Chat", type="secondary", use_container_width=True):
            st.session_state["messages"] = []
            st.session_state["pending_prompt"] = None
            st.rerun()

    return use_rag, selected_model, top_k


def _process_question(
    raw_question: str,
    *,
    api_key: str,
    use_rag: bool,
    selected_model: str,
    top_k: int,
) -> None:
    """Validate input, query cached pipeline, and append exchange to chat history."""
    validation_error = validate_question(raw_question)
    if validation_error:
        st.warning(validation_error)
        return

    if not api_key:
        st.warning(
            "GROQ_API_KEY belum dikonfigurasi. Atur `GROQ_API_KEY` pada file `.env` "
            "(untuk lokal) atau **App Settings → Secrets** (untuk Streamlit Community Cloud) "
            "terlebih dahulu."
        )
        return

    cleaned_question = raw_question.strip()
    st.session_state["messages"].append({"role": "user", "content": cleaned_question})
    with st.chat_message("user"):
        st.markdown(cleaned_question)

    with st.chat_message("assistant"):
        with st.spinner("Menelusuri dokumen & menyusun jawaban..."):
            pipeline = load_pipeline(api_key)
            result = pipeline.query(
                cleaned_question,
                use_rag=use_rag,
                top_k=top_k,
                model_name=selected_model,
            )

        deduped = deduplicate_sources(result.get("sources", [])) if use_rag else []
        assistant_msg = {
            "role": "assistant",
            "content": result.get("answer", ""),
            "mode": result.get("mode", "RAG" if use_rag else "Non-RAG"),
            "badge": format_meta_badge(result),
            "sources": deduped,
            "is_out_of_domain": bool(result.get("is_out_of_domain", False)),
            "error": result.get("error"),
        }
        _render_assistant_message(assistant_msg)
        st.session_state["messages"].append(assistant_msg)


def main() -> None:
    st.set_page_config(
        page_title="SIAKAD-RAG UINAM — Asisten Akademik & KTI FST",
        page_icon="🎓",
        layout="centered",
        initial_sidebar_state="expanded",
    )
    _inject_custom_styles()

    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "pending_prompt" not in st.session_state:
        st.session_state["pending_prompt"] = None

    use_rag, selected_model, top_k = _render_sidebar()
    _render_header()

    api_key = get_groq_api_key()
    if not api_key:
        st.warning(
            "**GROQ_API_KEY belum diset.** Untuk menjalankan chatbot secara lokal, salin "
            "`.env.example` menjadi `.env` lalu isi `GROQ_API_KEY=gsk_...`. Untuk Streamlit "
            "Community Cloud, tambahkan `GROQ_API_KEY` di menu **Settings → Secrets**."
        )

    if not st.session_state["messages"]:
        st.info(
            "Silakan ketik pertanyaan seputar aturan akademik, kemahasiswaan, penulisan KTI, "
            "atau etika penelitian UIN Alauddin Makassar di kolom bawah—atau pilih salah satu "
            "**Contoh Pertanyaan Cepat** di sidebar."
        )

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                _render_assistant_message(msg)

    pending = st.session_state.pop("pending_prompt", None)
    st.session_state["pending_prompt"] = None

    chat_input = st.chat_input(
        f"Tanyakan aturan akademik atau KTI UINAM (maks. {MAX_QUERY_LENGTH} karakter)..."
    )

    active_prompt = pending if pending is not None else chat_input
    if active_prompt is not None:
        _process_question(
            active_prompt,
            api_key=api_key,
            use_rag=use_rag,
            selected_model=selected_model,
            top_k=top_k,
        )


if __name__ == "__main__":
    main()
