import src.sqlite_patch  # noqa: F401

"""Core RAG and Non-RAG pipeline with cosine thresholding and Groq 429 retry resilience."""

from collections.abc import Callable
import os
from pathlib import Path
import time
from typing import Any

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import (
    CHROMA_DIR,
    EMBEDDING_MODEL,
    GROQ_MODEL,
    MAX_QUERY_LENGTH,
    MAX_TOKENS,
    RELEVANCE_THRESHOLD,
    TEMPERATURE,
    TOP_K,
)
from src.prompts import (
    NON_RAG_SYSTEM_PROMPT,
    OUT_OF_DOMAIN_RESPONSE,
    RAG_SYSTEM_PROMPT,
    format_context,
)

RETRY_BACKOFF_SECONDS: tuple[int, ...] = (5, 15, 30)
_PLACEHOLDER_API_KEYS: frozenset[str] = frozenset({"", "gsk_your_api_key_here"})


def _is_rate_limit_error(exc: Exception) -> bool:
    """Return True if an exception indicates a Groq HTTP 429 rate-limit error."""
    if getattr(exc, "status_code", None) == 429:
        return True
    response = getattr(exc, "response", None)
    if getattr(response, "status_code", None) == 429:
        return True
    message = str(exc).lower()
    return "429" in message or "rate limit" in message or "rate_limit" in message


def _empty_result(
    mode: str,
    *,
    answer: str = "",
    sources: list[dict[str, Any]] | None = None,
    max_score: float | None = None,
    retrieval_sec: float = 0.0,
    generation_sec: float = 0.0,
    is_out_of_domain: bool = False,
    error: str | None = None,
) -> dict[str, Any]:
    """Construct the standardized response dictionary returned by query()."""
    r_sec = round(retrieval_sec, 4)
    g_sec = round(generation_sec, 4)
    return {
        "answer": answer,
        "sources": [] if sources is None else sources,
        "max_score": None if max_score is None else round(float(max_score), 4),
        "retrieval_sec": r_sec,
        "generation_sec": g_sec,
        "latency_sec": round(r_sec + g_sec, 4),
        "mode": mode,
        "is_out_of_domain": is_out_of_domain,
        "error": error,
    }


class AcademicRAGPipeline:
    """Single-Turn Grounded Q&A pipeline backed by Cosine ChromaDB and Groq LLMs."""

    def __init__(
        self,
        api_key: str | None = None,
        chroma_dir: str | Path = CHROMA_DIR,
        default_model: str = GROQ_MODEL,
        relevance_threshold: float = RELEVANCE_THRESHOLD,
        embeddings: Embeddings | None = None,
        vectorstore: Any | None = None,
        llm_factory: Callable[[str, str], Any] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        load_dotenv()

        resolved_key = api_key if api_key is not None else os.getenv("GROQ_API_KEY", "")
        self.api_key: str = (resolved_key or "").strip()
        self.chroma_dir: Path = Path(chroma_dir)
        self.default_model: str = default_model
        self.relevance_threshold: float = relevance_threshold
        self._llm_factory = llm_factory or self._default_llm_factory
        self._sleep = sleep_fn
        self._llm_cache: dict[str, Any] = {}

        if vectorstore is not None:
            self.embeddings = embeddings
            self.vectorstore = vectorstore
        elif self.chroma_dir.exists() and any(self.chroma_dir.iterdir()):
            self.embeddings = embeddings or HuggingFaceEmbeddings(
                model_name=EMBEDDING_MODEL,
                model_kwargs={"device": "cpu"},
            )
            self.vectorstore = Chroma(
                persist_directory=str(self.chroma_dir),
                embedding_function=self.embeddings,
                collection_metadata={"hnsw:space": "cosine"},
            )
        else:
            self.embeddings = embeddings
            self.vectorstore = None

    @staticmethod
    def _default_llm_factory(model_name: str, api_key: str) -> ChatGroq:
        """Create a ChatGroq client with SDK retries disabled so custom backoff applies."""
        return ChatGroq(
            model=model_name,
            api_key=api_key,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            max_retries=0,
        )

    def _get_llm(self, model_name: str) -> Any:
        if model_name not in self._llm_cache:
            self._llm_cache[model_name] = self._llm_factory(model_name, self.api_key)
        return self._llm_cache[model_name]

    def _invoke_with_retry(self, llm: Any, messages: list[Any]) -> tuple[str, float]:
        """Invoke Groq LLM with exponential backoff (5s, 15s, 30s) on HTTP 429."""
        start = time.perf_counter()
        last_exc: Exception | None = None

        for attempt in range(len(RETRY_BACKOFF_SECONDS) + 1):
            try:
                response = llm.invoke(messages)
                content = getattr(response, "content", str(response))
                return str(content).strip(), time.perf_counter() - start
            except Exception as exc:
                last_exc = exc
                if _is_rate_limit_error(exc) and attempt < len(RETRY_BACKOFF_SECONDS):
                    self._sleep(RETRY_BACKOFF_SECONDS[attempt])
                    continue
                raise

        assert last_exc is not None
        raise last_exc

    def query(
        self,
        question: str,
        use_rag: bool = True,
        top_k: int = TOP_K,
        model_name: str | None = None,
    ) -> dict[str, Any]:
        """Process a single-turn user question in RAG or Non-RAG mode."""
        mode = "RAG" if use_rag else "Non-RAG"

        cleaned_question = (question or "").strip()
        if not cleaned_question:
            return _empty_result(
                mode,
                error="Pertanyaan tidak boleh kosong. Silakan masukkan pertanyaan Anda.",
            )

        if len(cleaned_question) > MAX_QUERY_LENGTH:
            return _empty_result(
                mode,
                error=(
                    f"Pertanyaan terlalu panjang ({len(cleaned_question)} karakter). "
                    f"Maksimal {MAX_QUERY_LENGTH} karakter per pertanyaan."
                ),
            )

        if self.api_key in _PLACEHOLDER_API_KEYS:
            return _empty_result(
                mode,
                error=(
                    "GROQ_API_KEY belum dikonfigurasi. Tambahkan GROQ_API_KEY di file "
                    ".env (lokal) atau Streamlit Secrets sebelum mengirim pertanyaan."
                ),
            )

        selected_model = model_name or self.default_model
        retrieval_sec = 0.0
        sources: list[dict[str, Any]] = []
        max_score: float | None = None

        if use_rag:
            if self.vectorstore is None:
                return _empty_result(
                    mode,
                    error=(
                        f"Folder indeks ChromaDB '{self.chroma_dir}' tidak ditemukan atau kosong. "
                        "Jalankan 'python -m src.ingest' terlebih dahulu untuk membangun indeks."
                    ),
                )

            try:
                t0 = time.perf_counter()
                retrieved = self.vectorstore.similarity_search_with_relevance_scores(
                    cleaned_question,
                    k=top_k,
                )
                retrieval_sec = time.perf_counter() - t0
            except Exception as exc:
                return _empty_result(
                    mode,
                    error=f"Gagal melakukan pencarian pada ChromaDB: {exc}",
                )

            if retrieved:
                max_score = max(float(score) for _, score in retrieved)

            if not retrieved or max_score is None or max_score < self.relevance_threshold:
                return _empty_result(
                    mode,
                    answer=OUT_OF_DOMAIN_RESPONSE,
                    sources=[],
                    max_score=max_score,
                    retrieval_sec=retrieval_sec,
                    generation_sec=0.0,
                    is_out_of_domain=True,
                    error=None,
                )

            docs = [doc for doc, _ in retrieved]
            context = format_context(docs)
            sources = [
                {
                    "source": doc.metadata.get("source", "Dokumen Tidak Diketahui"),
                    "page": doc.metadata.get("page", "?"),
                    "score": round(float(score), 4),
                    "snippet": (doc.page_content or "").strip()[:300],
                }
                for doc, score in retrieved
            ]
            messages = [
                SystemMessage(content=RAG_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"Konteks Dokumen Resmi UINAM:\n{context}\n\n"
                        f"Pertanyaan Pengguna:\n{cleaned_question}"
                    )
                ),
            ]
        else:
            messages = [
                SystemMessage(content=NON_RAG_SYSTEM_PROMPT),
                HumanMessage(content=cleaned_question),
            ]

        try:
            llm = self._get_llm(selected_model)
            answer, generation_sec = self._invoke_with_retry(llm, messages)
        except Exception as exc:
            return _empty_result(
                mode,
                sources=sources,
                max_score=max_score,
                retrieval_sec=retrieval_sec,
                generation_sec=0.0,
                is_out_of_domain=False,
                error=f"Gagal memanggil Groq API ({selected_model}): {exc}",
            )

        return _empty_result(
            mode,
            answer=answer,
            sources=sources,
            max_score=max_score,
            retrieval_sec=retrieval_sec,
            generation_sec=generation_sec,
            is_out_of_domain=False,
            error=None,
        )
