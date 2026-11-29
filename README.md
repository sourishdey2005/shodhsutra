# ShodhSutra (शोधसूत्र) v2.0 — Multi-Modal Hybrid RAG Research Synthesis Workbench

[![Live Demo](https://img.shields.io/badge/Live_Demo-shodhsutra.onrender.com-18181B?style=flat-square)](https://shodhsutra.onrender.com)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![NVIDIA NIM](https://img.shields.io/badge/Inference-NVIDIA_NIM_4--Brain-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://build.nvidia.com/)
[![Hybrid RAG](https://img.shields.io/badge/Retrieval-SQLite_FTS5_%2B_RRF-4F46E5?style=flat-square)](#hybrid-retrieval--reranking-pipeline)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)

**ShodhSutra** (*Thread of Research*) is a multi-tenant, low-resource Agentic RAG research studio engineered to ingest, profile, and synthesize multiple academic papers (`.pdf`, `.docx`, `.txt`, and live **arXiv** URLs/IDs) within a **512 MB RAM ceiling** at **$0/month cloud hosting cost**.

Designed to eliminate heavy PyTorch runtimes and external vector database daemons, ShodhSutra combines **SQLite FTS5 (BM25)** with cloud dense embeddings (`nvidia/nv-embedqa-e5-v5`) via **Reciprocal Rank Fusion (RRF)**, a **4-Brain NVIDIA NIM Nemotron architecture**, client-side **Mermaid.js methodology lineage graphs**, automated **BibTeX/LaTeX exports**, and an **LLM-as-a-Judge Citation Faithfulness Auditor**.

---

## Key Features

* **Direct arXiv & URL Paper Ingestion:** Paste bare arXiv IDs (e.g., `2304.08069`), `arxiv.org/abs/...` links, or direct PDF URLs to automatically fetch bibliographic metadata via the **arXiv Atom XML API** and stream the manuscript into your workspace.
* **Multi-Format Batch Upload:** Drag-and-drop multiple `.pdf`, `.docx`, and `.txt` files simultaneously with automatic page-level indexing (`PyMuPDF` + `python-docx`).
* **4-Brain NVIDIA NIM Orchestration:** Routes each stage of the academic workflow to a specialized Nemotron model:
  1. **Structured Metadata & BibTeX Profiling (`nvidia/nemotron-3-nano-omni-30b-a3b-reasoning`):** Extracts JSON research cards (*Title, Authors, Venue, Year, DOI, Core Problem, Dataset, Methodology, Metrics, Limitations*) upon ingestion.
  2. **Visual & Table Parsing (`nvidia/nemotron-3.5-super-vl-120b-a12b`):** Inspects figure-heavy or scanned PDF pages to extract quantitative table values, plot trends, and system architecture blocks.
  3. **Citation-Grounded Streaming Q&A (`nvidia/nemotron-3.5-lightning-30b-a3b`):** Streams real-time answers over retrieved chunks with mandatory inline citations (`[Filename, p. X]`) and collapsible reasoning traces (`delta.reasoning_content`).
  4. **Cross-Paper Literature Synthesis (`nvidia/nemotron-3-ultra-550b-a55b`):** Generates executive cross-paper syntheses, comparative literature matrices, and open research gap analyses across the entire session corpus.
* **Hybrid Dense + Sparse Retrieval with RRF:** Combines SQLite `FTS5` BM25 lexical rankings with `nvidia/nv-embedqa-e5-v5` dense cosine similarity via **Reciprocal Rank Fusion (RRF)** and a multi-paper diversity penalty so queries draw balanced evidence across all uploaded papers.
* **Automated Citation Faithfulness Auditor (RAGAS-Style):** Audits every generated Q&A response against retrieved source chunks using `Nemotron-3-Nano` and renders a live `Citation Faithfulness: XX% Verified` badge.
* **Methodology Lineage Graph & Academic Exports:** Renders interactive **Mermaid.js** methodology relationship diagrams alongside one-click **BibTeX (`shodhsutra_references.bib`)**, **Markdown**, and **LaTeX (`\begin{table}`)** exports.
* **Per-Session Workspace Isolation:** Generates a browser-scoped `X-Session-ID` UUID so concurrent visitors on the live deployment operate in isolated SQLite workspaces without collisions.

---

## System Architecture

```text
┌────────────────────────────────────────────────────────────────────────────┐
│                   ShodhSutra v2.0 Unified FastAPI Server                   │
│                     (< 130 MB Peak Memory Footprint)                       │
├───────────────────────┬──────────────────────────┬─────────────────────────┤
│   Ingestion Layer     │   Hybrid Corpus Store    │   4-Brain NIM Router    │
│ • arXiv Atom XML API  │ • SQLite FTS5 (BM25)     │ • Nano-30B (Profile/    │
│ • Async HTTPX Stream  │ • NVIDIA NIM Embeddings  │   Graph & Audit)        │
│ • PyMuPDF + Docx      │   (nv-embedqa-e5-v5)     │ • Super-VL-120B (Diag)  │
│ • Session UUID Filter │ • Pure-Python RRF Fusion │ • Lightning-30B (QA)    │
│                       │                          │ • Ultra-550B (Matrix)   │
└───────────────────────┴──────────────────────────┴─────────────────────────┘
                                     │
                         Server-Sent Events (SSE)
                                     ▼
        Self-Contained Swiss-Editorial Workbench (HTML5 + Mermaid.js)

```

---

## Project Structure

```text
shodhsutra/
├── main.py              # FastAPI server, session routing, SSE streaming & export APIs
├── brain.py             # 4-Brain NVIDIA NIM client, embeddings, Mermaid & faithfulness auditor
├── rag_engine.py        # arXiv Atom API fetcher, multi-format parser & SQLite FTS5 + RRF engine
├── requirements.txt     # Minimal dependencies (<130 MB runtime RAM)
├── .env.example         # Environment variable template
└── static/
    └── index.html         # Self-contained editorial research workbench UI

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

Obtain a free API key from [NVIDIA NIM](https://build.nvidia.com/) and export it in your shell (or create a `.env` file):

```bash
export NVIDIA_API_KEY="nvapi-your-api-key-here"

```

### 4. Start the Application

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload

```

Open `http://localhost:8000` in your browser.

---

## Cloud Deployment (Render / Koyeb Free Tier)

ShodhSutra deploys as a single unified Python web service on **512 MB RAM** instances with zero external database dependencies:

* **Build Command:** `pip install -r requirements.txt`
* **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
* **Environment Variable:** `NVIDIA_API_KEY=nvapi-...`

---

## Author

**Sourish Dey**

* GitHub: [@sourishdey2005](https://github.com/sourishdey2005)
* Live Deployment: [shodhsutra.onrender.com](https://www.google.com/url?sa=E&source=gmail&q=https://shodhsutra.onrender.com)

```

```
