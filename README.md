# SIAKAD-RAG UINAM

**Asisten Layanan Informasi Akademik & Karya Tulis Ilmiah (KTI) Berbasis Retrieval-Augmented Generation (RAG) untuk Fakultas Sains dan Teknologi (FST) UIN Alauddin Makassar.**

Aplikasi ini dibangun sebagai **Capstone Project Kecerdasan Buatan (MK55)** Program Studi Sistem Informasi FST UIN Alauddin Makassar menggunakan *tech stack* 100% gratis dan dioptimalkan untuk batas RAM 1 GB pada **Streamlit Community Cloud**.

---

## Ringkasan Fitur & Prinsip Desain

- **Mode Percakapan (*Single-Turn Grounded Q&A*):** Setiap pertanyaan diproses secara mandiri terhadap indeks ChromaDB untuk mencegah *context drift*, menjaga presisi *retrieval*, dan menghemat kuota *token per minute* (TPM) Groq.
- **Perbandingan RAG vs. Non-RAG:** Pengguna dapat beralih langsung di sidebar antara **Mode RAG** (berbasis 4 dokumen resmi UINAM + sitasi halaman) dan **Mode Non-RAG** (LLM polos sebagai *baseline* evaluasi).
- **Mitigasi Halusinasi 2 Lapis (*Tabayyun*):**
  1. *Cosine Relevance Threshold* (`>= 0.30`): pertanyaan di luar domain yang skor kemiripannya di bawah ambang langsung ditolak sopan tanpa memanggil LLM.
  2. *Strict Negative Constraint & Mandatory Citation*: setiap jawaban faktual wajib mencantumkan `[Nama Dokumen, Hal. X]` dan dilarang mengarang di luar konteks.
- **Privasi & Keamanan (*Amanah*):** `GROQ_API_KEY` tidak pernah di-*hardcode* dan tidak ada penyimpanan data pribadi (PII) pengguna.

---

## Arsitektur Sistem

```mermaid
flowchart LR
    A["4 PDF Resmi UINAM (/data)"] --> B["PyPDF Loader & Whitespace Cleaning"]
    B --> C["RecursiveCharacterTextSplitter (1000 char, overlap 200)"]
    C --> D["Embedding: paraphrase-multilingual-MiniLM-L12-v2 (CPU)"]
    D --> E[("ChromaDB Persistent (./chroma_db, Cosine Space)")]

    U["Pengguna (Mahasiswa/Dosen)"] --> F["Streamlit Web UI (@st.cache_resource)"]
    F --> G{"Mode Inferensi"}
    G -- "Mode RAG" --> H["Cosine Similarity Search (Top-K = 4, Threshold >= 0.30)"]
    E --> H
    H --> I["Prompt Builder (System Prompt + Negative Constraint + Konteks)"]
    G -- "Mode Non-RAG (Baseline)" --> J["Prompt Polos Tanpa Konteks"]
    I --> K["Groq API (openai/gpt-oss-120b + Retry 429)"]
    J --> K
    K --> L["Jawaban + Sitasi [Dokumen, Hal. X] + Latensi"]
    L --> F
```

### Spesifikasi Komponen Teknis

| Komponen | Spesifikasi |
| :--- | :--- |
| **Model LLM Utama** | Groq API — `openai/gpt-oss-120b` (fallback: `openai/gpt-oss-20b`), *exponential backoff retry* 3x (`5s`, `15s`, `30s`) untuk HTTP 429 |
| **Model Embedding** | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dimensi, PyTorch CPU-only) |
| **Vector Database** | ChromaDB Persistent (`langchain-chroma`, `hnsw:space = "cosine"`, patch `pysqlite3` untuk Linux) |
| **Chunking** | `RecursiveCharacterTextSplitter` (`chunk_size=1000`, `chunk_overlap=200`) |
| **Parameter Inferensi** | `temperature=0.1`, `top_k=4` (slider 2–6), `max_tokens=1024`, `relevance_threshold=0.30`, `max_query_length=500` |
| **Runtime & Hosting** | Python 3.11, LangChain, PyPDF, Streamlit Community Cloud |

> **Catatan Pembaruan Model Groq:** `llama-3.3-70b-versatile` dan `llama-3.1-8b-instant` pada katalog API Groq saat pengujian mengembalikan `404 model_not_found`, sehingga konfigurasi `src/config.py` menggunakan model aktif terverifikasi `openai/gpt-oss-120b` dan `openai/gpt-oss-20b`.

---

## Basis Pengetahuan (4 Dokumen PDF Resmi UINAM)

Seluruh dokumen bersifat publik, legal untuk penggunaan akademik, bebas PII, dan telah lulus **Phase 1 Gate** (`scripts/verify_pdfs.py`: ukuran < 50 MB dan teks terekstrak >= 500 karakter). Total indeks: **331 halaman → 829 chunk** (`chroma_db/` berukuran **8,97 MB**).

| File di `data/` | Label Sitasi (`DOCUMENT_LABELS`) | Hal | Chunk | Tautan Resmi |
| :--- | :--- | ---: | ---: | :--- |
| `01_pedoman_edukasi_uinam_2025.pdf` | Pedoman Edukasi UINAM 2025 | 82 | 282 | [Unduh PDF](https://kemahasiswaan.uin-alauddin.ac.id/wp-content/uploads/PEDOMAN-EDUKASI-UIN-ALAUDDIN-2025-.pdf) |
| `02_buku_pedoman_mahasiswa_uinam_2024.pdf` | Buku Pedoman Mahasiswa UINAM 2024 | 118 | 260 | [Unduh PDF](https://kemahasiswaan.uin-alauddin.ac.id/wp-content/uploads/Buku-Pedoman-Mahasiswa-2024-Fix-.pdf) |
| `03_pedoman_pkti_uinam_2023.pdf` | Pedoman PKTI UINAM 2023 | 117 | 252 | [Unduh PDF](https://uin-alauddin.ac.id/assets/file/profil/pedoman-pkti-2023.pdf) |
| `04_kode_etik_penelitian_uinam.pdf` | Kode Etik Penelitian UINAM | 14 | 35 | [Unduh PDF](https://data.uin-alauddin.ac.id/assets/dasarhukum/kode%20etik%20penelitian(ok).pdf) |

> **Catatan Dataset ke-4:** Tautan awal `fis.fst.uin-alauddin.ac.id/assets/file/Pedoman_Karya_Tulis_Ilmiah_FST_UINAM.pdf` tidak dapat dijangkau (`HTTP 522`), sehingga diganti dengan dokumen resmi publik berbasis teks **Kode Etik Penelitian UIN Alauddin Makassar** dari `data.uin-alauddin.ac.id`.

---

## Struktur Repositori

```text
rag-uinam/
├── .streamlit/
│   └── config.toml                 # Tema akademis hijau zamrud UINAM
├── app.py                          # Antarmuka Streamlit (@st.cache_resource + session_state)
├── requirements.txt                # Dependensi Python 3.11 + PyTorch CPU-only
├── .env.example                    # Template variabel lingkungan GROQ_API_KEY
├── .gitignore                      # Abaikan .env, __pycache__, .venv (chroma_db/ dikomit <50 MB)
├── README.md                       # Dokumentasi arsitektur, instalasi, deploy, dan evaluasi
├── data/                           # 4 PDF resmi UINAM (total 6,7 MB)
│   ├── 01_pedoman_edukasi_uinam_2025.pdf
│   ├── 02_buku_pedoman_mahasiswa_uinam_2024.pdf
│   ├── 03_pedoman_pkti_uinam_2023.pdf
│   └── 04_kode_etik_penelitian_uinam.pdf
├── chroma_db/                      # Indeks ChromaDB persisten (Cosine Space, 8,97 MB)
├── src/
│   ├── __init__.py
│   ├── sqlite_patch.py             # Patch pysqlite3 (wajib diimpor di baris ke-1)
│   ├── config.py                   # Konfigurasi terpusat & DOCUMENT_LABELS
│   ├── ingest.py                   # Reset idempoten -> PyPDF -> cleaning -> Cosine ChromaDB
│   ├── prompts.py                  # System prompt RAG (negative constraint) & Non-RAG
│   └── rag_pipeline.py             # Retrieval, cosine threshold, Groq + retry 429
├── scripts/
│   ├── verify_pdfs.py              # Phase 1 Gate: cek halaman, ukuran, dan karakter PDF
│   ├── smoke_test.py               # Uji cepat 2 in-domain (RAG vs Non-RAG) + 1 OOD
│   └── evaluate.py                 # Evaluasi otomatis 15 skenario & grafik 300 DPI (Fase 4)
├── tests/                          # Unit test otomatis (pytest)
└── eval/
    └── results/                    # Output evaluasi CSV, JSON, dan grafik PNG (Fase 4)
```

---

## Panduan Instalasi & Menjalankan Secara Lokal

Prasyarat: **Python 3.11** dan API Key gratis dari [Groq Console](https://console.groq.com).

```bash
# 1. Clone repositori
git clone https://github.com/nauvalrahidan123-lab/rag-uinam.git
cd rag-uinam

# 2. Buat dan aktifkan virtual environment Python 3.11
python3.11 -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
# .\.venv\Scripts\Activate.ps1

# 3. Instal dependensi (otomatis memakai PyTorch CPU-only di Linux)
pip install --upgrade pip
pip install -r requirements.txt

# 4. Konfigurasi API Key Groq
cp .env.example .env
# Edit .env dan isi: GROQ_API_KEY=gsk_...

# 5. (Opsional) Verifikasi 4 PDF & bangun ulang indeks ChromaDB secara idempoten
python scripts/verify_pdfs.py
python -m src.ingest

# 6. Jalankan aplikasi web Streamlit
streamlit run app.py
```

---

## Panduan Deploy ke Streamlit Community Cloud

1. Masuk ke [share.streamlit.io](https://share.streamlit.io) dan klik **Create app**.
2. Pilih repositori **`nauvalrahidan123-lab/rag-uinam`**, branch **`main`**, dan main file path **`app.py`**.
3. Buka **Advanced settings**:
   - Pilih **Python version: `3.11`** *(wajib agar `pysqlite3-binary` dan wheel dependensi terpasang tanpa kegagalan kompilasi)*.
   - Pada kolom **Secrets**, tambahkan:
     ```toml
     GROQ_API_KEY = "gsk_your_actual_groq_api_key"
     ```
4. Klik **Deploy**.
   - Karena `chroma_db/` (8,97 MB) sudah ikut terkomit di repositori, proses *cold start* berlangsung instan. Jika `chroma_db/` belum tersedia, `app.py` otomatis membangunnya sekali di dalam `@st.cache_resource`.
   - `requirements.txt` mengunci PyTorch CPU-only (`--extra-index-url https://download.pytorch.org/whl/cpu`) agar tetap aman dalam batas RAM 1 GB Streamlit Community Cloud.

---

## Pengujian & Evaluasi

```bash
# Jalankan seluruh unit test (membutuhkan pytest)
pytest -v

# Cek kompilasi sintaks seluruh skrip
python -m py_compile app.py src/*.py scripts/*.py

# Smoke test cepat (2 in-domain RAG vs Non-RAG + 1 out-of-domain)
python scripts/smoke_test.py

# Evaluasi otomatis 15 skenario + grafik 300 DPI (tersedia setelah Fase 4)
python scripts/evaluate.py
```
