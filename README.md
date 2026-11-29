# ShodhSutra (शोधसूत्र) — Low-Resource Multi-Modal Research Synthesis Workbench

[![Live Demo](https://img.shields.io/badge/Live_Demo-shodhsutra.onrender.com-18181B?style=flat-square)](https://shodhsutra.onrender.com)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![NVIDIA NIM](https://img.shields.io/badge/Inference-NVIDIA_NIM_4--Brain-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://build.nvidia.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)

**ShodhSutra** (*Thread of Research*) is a lightweight, multi-document Agentic RAG research studio engineered to ingest, profile, and synthesize multiple academic papers (`.pdf`, `.docx`, `.txt`) under a **512 MB RAM ceiling** at **$0 cloud hosting cost**.

Unlike conventional RAG pipelines that rely on heavy PyTorch embeddings or standalone vector database daemons, ShodhSutra pairs **SQLite FTS5 (BM25 + cross-paper diversity reranking)** with a **4-Brain NVIDIA NIM Nemotron architecture** to deliver structured literature matrices, visual figure/table extraction, and page-cited conversational Q&A.

---

## Key Capabilities

* **Multi-Format Batch Ingestion:** Upload multiple `.pdf`, `.docx`, and `.txt` papers simultaneously using `PyMuPDF` (`fitz`) and `python-docx` with automatic page-level indexing.
* **4-Brain NVIDIA NIM Orchestration:** Routes every stage of the research lifecycle to a specialized Nemotron model:
  1. **Metadata Profiling (`nvidia/nemotron-3-nano-omni-30b-a3b-reasoning`):** Asynchronously extracts structured JSON cards (*Title, Year, Core Problem, Dataset, Methodology, Key Metrics, Limitations*) upon upload.
  2. **Visual & Table Parsing (`nvidia/nemotron-3.5-super-vl-120b-a12b`):** Renders diagram-heavy or scanned PDF pages to extract quantitative benchmarks, plots, and system architecture blocks.
  3. **Citation-Grounded Q&A (`nvidia/nemotron-3.5-lightning-30b-a3b`):** Streams real-time answers over retrieved chunks with mandatory inline citations (`[Filename, p. X]`) and collapsible reasoning traces (`delta.reasoning_content`).
  4. **Cross-Paper Synthesis (`nvidia/nemotron-3-ultra-550b-a55b`):** Generates publication-grade executive syntheses, comparative literature tables, and open research gap analyses across the entire corpus.
* **Zero-Daemon Hybrid Retrieval:** Uses embedded SQLite `FTS5` with Porter stemming and a multi-paper diversity penalty so cross-paper queries retrieve balanced evidence across every uploaded document.
* **One-Click Academic Export:** Export generated comparative literature matrices directly to **Markdown** or ready-to-compile **LaTeX (`\begin{table}`)** syntax.

---

## System Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                     ShodhSutra Unified FastAPI Server                   │
│                        (< 110 MB Peak Memory Footprint)                 │
├──────────────────────┬──────────────────────────┬───────────────────────┤
│   Document Parser    │   Embedded Corpus Store  │   4-Brain NIM Router  │
│  PyMuPDF + Docx      │   SQLite FTS5 (BM25) +   │  Nano-30B (Profile)   │
│  Page-Aware Chunking │   Diversity Reranker     │  Super-VL-120B (Diag) │
│                      │                          │  Lightning-30B (QA)   │
│                      │                          │  Ultra-550B (Matrix)  │
└──────────────────────┴──────────────────────────┴───────────────────────┘
                                    │
                        Server-Sent Events (SSE)
                                    ▼
             Swiss-Editorial Split-Pane Workbench (HTML/Tailwind)

```

---

## Project Structure

```text
shodhsutra/
├── main.py              # Unified FastAPI application & SSE streaming endpoints
├── brain.py             # 4-Brain NVIDIA NIM client, intent router & reasoning parser
├── rag_engine.py        # Multi-format parser, SQLite FTS5 index & diversity reranker
├── requirements.txt     # Minimal Python dependencies (<110 MB runtime RAM)
├── .env.example         # Environment variable template
└── static/
    └── index.html         # Single-file Swiss-editorial research workbench UI

```

---

## Local Setup & Execution

### 1. Clone the Repository

```bash
git clone [https://github.com/sourishdey2005/shodhsutra.git](https://github.com/sourishdey2005/shodhsutra.git)
cd shodhsutra

```

### 2. Install Dependencies

Using `uv` (recommended) or standard `pip`:

```bash
# With uv
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt

# Or with pip
pip install -r requirements.txt

```

### 3. Configure Environment Variables

Obtain a free API key from [NVIDIA NIM](https://build.nvidia.com/) and set it in your environment:

```bash
export NVIDIA_API_KEY="nvapi-your-api-key-here"

```

### 4. Run the Workbench

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload

```

Open `http://localhost:8000` in your browser.

---

## Cloud Deployment (Render / Koyeb Free Tier)

ShodhSutra runs as a single unified Python web service on **512 MB RAM** instances:

* **Build Command:** `pip install -r requirements.txt`
* **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
* **Environment Variable:** `NVIDIA_API_KEY=nvapi-...`

---

## Author

**Sourish Dey**

* GitHub: [@sourishdey2005](https://github.com/sourishdey2005)
* Live Deployment: [shodhsutra.onrender.com](https://www.google.com/url?sa=E&source=gmail&q=https://shodhsutra.onrender.com)
