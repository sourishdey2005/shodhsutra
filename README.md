# ShodhSutra (शोधसूत्र) — Multi-Modal Agentic RAG & Literature Synthesis Workbench

[![Live Demo](https://img.shields.io/badge/Live_Demo-shodhsutra.onrender.com-18181B?style=flat-square)](https://shodhsutra.onrender.com)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![NVIDIA NIM](https://img.shields.io/badge/Inference-NVIDIA_NIM_4--Brain-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://build.nvidia.com/)
[![Retrieval](https://img.shields.io/badge/Retrieval-SQLite_FTS5_%2B_RRF-4F46E5?style=flat-square)](#hybrid-retrieval--reranking-pipeline)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)

**ShodhSutra** (*Thread of Research*) is a multi-tenant, low-resource Agentic RAG and literature synthesis studio engineered to ingest, profile, cross-examine, and reproduce academic research papers (`.pdf`, `.docx`, `.txt`, and live **arXiv** URLs/IDs) within a **512 MB RAM cloud ceiling** at **$0/month hosting cost**.

Designed specifically to eliminate heavy PyTorch runtimes and external vector database daemons, ShodhSutra combines embedded **SQLite FTS5 (BM25)** with cloud dense embeddings (`nvidia/nv-embedqa-e5-v5`) via **Reciprocal Rank Fusion (RRF)**, a **4-Brain NVIDIA NIM Nemotron architecture**, interactive **click-to-inspect PDF page provenance**, **Semantic Scholar citation snowballing**, **Paper-to-Code PyTorch/LaTeX blueprint generation**, and an **LLM-as-a-Judge Citation Faithfulness Auditor**.

---

<img width="1903" height="855" alt="image" src="https://github.com/user-attachments/assets/d5e1513b-ae4a-45c3-818c-692ad53dce79" />


## Core Capabilities

### 1. Multi-Modal & Multi-Source Corpus Ingestion
* **Direct arXiv & URL Ingestion:** Paste bare arXiv identifiers (e.g., `2304.08069`), `arxiv.org/abs/...` links, or direct PDF URLs to automatically fetch bibliographic metadata via the **arXiv Atom XML API** and stream the manuscript into your session workspace.
* **Multi-Format Batch Upload:** Drag-and-drop multiple `.pdf`, `.docx`, and `.txt` documents simultaneously with automatic page-level text and table extraction via `PyMuPDF` (`fitz`) and `python-docx`.
* **Per-Session Multi-Tenant Isolation:** Generates a browser-scoped `X-Session-ID` UUID (`localStorage`) so concurrent users on the live deployment operate in isolated SQLite workspaces without data collisions.

### 2. 4-Brain NVIDIA NIM Inference Architecture
Instead of routing every task through a single monolithic LLM, ShodhSutra orchestrates four specialized Nemotron models based on latency, reasoning depth, and visual modality:

| Brain Role | NVIDIA NIM Model ID | Responsibility |
| :--- | :--- | :--- |
| **1. Metadata, Graph & Audit Brain** | `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | Extracts structured JSON paper cards (*Title, Authors, Venue, Year, DOI, Problem, Dataset, Methodology, Metrics, Limitations*), generates Mermaid.js lineage graphs, extracts benchmark chart data, and runs post-generation faithfulness audits. |
| **2. Vision-Language Diagram Brain** | `nvidia/nemotron-3.5-super-vl-120b-a12b` | Renders figure-heavy, table-dense, or scanned PDF pages at 120 DPI to extract quantitative benchmark values, plot trends, and system architecture blocks missed by plain text parsers. |
| **3. Citation-Grounded Q&A Brain** | `nvidia/nemotron-3.5-lightning-30b-a3b` | Streams real-time answers via Server-Sent Events (SSE) with separated reasoning traces (`delta.reasoning_content`) and mandatory inline citations (`[Filename, p. X]`). |
| **4. Deep Synthesis & Code Brain** | `nvidia/nemotron-3-ultra-550b-a55b` | Synthesizes cross-paper literature reviews, comparative matrices, `\cite{key}`-grounded LaTeX Related Work sections, and PyTorch + `algorithm2e` implementation blueprints. |

### 3. Hybrid Dense + Sparse Retrieval with Reciprocal Rank Fusion (RRF)
* **Sparse Lexical Ranking:** Embedded **SQLite FTS5** with Porter stemming (`porter unicode61`) and native BM25 scoring.
* **Zero-RAM Cloud Dense Embeddings:** Computes semantic embeddings via **`nvidia/nv-embedqa-e5-v5`** (`input_type="passage"` / `"query"`) and stores compact `float32` binary blobs directly in SQLite.
* **RRF + Multi-Paper Diversity Reranking:** Fuses sparse and dense ranks using $RRF(d) = \sum \frac{1}{60 + r(d)}$ and applies a cross-paper diversity weight $\frac{1}{1 + 0.3 \cdot c_{\text{paper}}}$ so multi-document queries pull balanced evidence across every uploaded paper.

### 4. Interactive Provenance, Discovery & Reproducibility Tools
* **Click-to-Inspect Citation Drawer:** Every `[Filename, p. X]` badge in Q&A responses is clickable, opening a slide-over drawer displaying the **verbatim retrieved chunk** alongside a **rendered PNG snapshot of that exact PDF page**.
* **RAGAS-Style Citation Faithfulness Auditor:** Automatically evaluates every streamed answer against retrieved source excerpts via `Nemotron-3-Nano` and displays a live `Citation Faithfulness: XX% Verified` score.
* **Semantic Scholar Citation Snowballing:** Queries the **Semantic Scholar Graph API** using your indexed papers to surface top foundational references and newer citing follow-up papers with one-click **`+ Ingest`** into your active session.
* **Autonomous Related Work (`\LaTeX`) Drafter:** Writes a publication-ready IEEE/Elsevier `\section{Related Work}` narrative using the exact deterministic `\cite{key}` identifiers exported by **`Export .bib`**.
* **Paper-to-Code Implementation Blueprint:** Extracts mathematical formulations, tensor dimensions, and loss functions from any indexed paper into a runnable **PyTorch `nn.Module` skeleton** and **LaTeX `algorithm2e`** pseudocode block.
* **Visual Analytics & Academic Exports:** Renders **Chart.js** quantitative benchmark leaderboards, **Mermaid.js** methodology lineage graphs, and one-click **BibTeX (`.bib`)**, **Markdown**, and **LaTeX (`\begin{table}`)** exports.

---

## System Architecture

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│                    ShodhSutra v3.0 Unified FastAPI Server                    │
│                      (< 135 MB Peak Memory Footprint)                        │
├────────────────────────┬──────────────────────────┬──────────────────────────┤
│    Ingestion Layer     │   Hybrid Corpus Store    │    4-Brain NIM Router    │
│ • arXiv Atom XML API   │ • SQLite FTS5 (BM25)     │ • Nano-30B (Profile,     │
│ • Semantic Scholar API │ • NVIDIA NIM Embeddings  │   Graph, Chart & Audit)  │
│ • Async HTTPX Stream   │   (nv-embedqa-e5-v5)     │ • Super-VL-120B (Diag)   │
│ • PyMuPDF + Docx       │ • Pure-Python RRF Fusion │ • Lightning-30B (QA)     │
│ • Session UUID Filter  │ • On-Demand Page PNGs    │ • Ultra-550B (Synthesis, │
│                        │                          │   LaTeX & PyTorch Code)  │
└────────────────────────┴──────────────────────────┴──────────────────────────┘
                                       │
                           Server-Sent Events (SSE)
                                       ▼
    Self-Contained Editorial Workbench (HTML5 + CSS3 + Chart.js + Mermaid.js)

```

---

## Project Structure

```text
shodhsutra/
├── main.py              # FastAPI routes, SSE streaming, citation inspector & discovery APIs
├── brain.py             # 4-Brain NVIDIA NIM client, embeddings, LaTeX/code drafters & auditor
├── rag_engine.py        # arXiv & Semantic Scholar clients, SQLite FTS5 + RRF engine & PDF renderer
├── requirements.txt     # Lightweight dependencies (<135 MB runtime RAM)
├── .env.example         # Environment variable template
└── static/
    └── index.html         # Self-contained Swiss-editorial workbench & citation drawer UI

```

---

## API Endpoints Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Health check and API configuration status |
| `GET` | `/api/papers` | Lists all profiled papers in the active `X-Session-ID` workspace |
| `POST` | `/api/upload` | Batch-ingests `.pdf`, `.docx`, or `.txt` files with optional VL-120B figure parsing |
| `POST` | `/api/ingest-url` | Fetches and indexes a paper from a bare arXiv ID, arXiv URL, or direct PDF link |
| `DELETE` | `/api/papers/{filename}` | Removes a specific paper and its chunks from the active session |
| `POST` | `/api/synthesize` | Generates cross-paper synthesis markdown, Mermaid graph, and Chart.js metrics |
| `POST` | `/api/related-work` | Drafts a `\cite{key}`-grounded LaTeX Related Work section |
| `POST` | `/api/blueprint/{filename}` | Generates a PyTorch `nn.Module` skeleton and LaTeX `algorithm2e` pseudocode |
| `GET` | `/api/inspect` | Returns verbatim text chunks and base64 PNG page image for `[Filename, p. X]` |
| `GET` | `/api/discover` | Snowballs foundational and citing papers via Semantic Scholar Graph API |
| `GET` | `/api/bibtex` | Exports deterministic BibTeX entries (`shodhsutra_references.bib`) |
| `POST` | `/api/chat` | Streams SSE reasoning traces, cited answers, and faithfulness audit scores |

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

Obtain a free API key from [NVIDIA NIM](https://build.nvidia.com/) and export it in your environment (or create a `.env` file):

```bash
export NVIDIA_API_KEY="nvapi-your-api-key-here"

```

### 4. Start the Application

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload

```

Open `http://localhost:8000` in your browser.

---

## Cloud Deployment (Render)

ShodhSutra deploys as a single unified Python web service on **512 MB RAM** instances with zero external database dependencies:

* **Build Command:** `pip install -r requirements.txt`
* **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
* **Environment Variable:** `NVIDIA_API_KEY=nvapi-...`

---

## License & Author

Released under the **MIT License**.

**Sourish Dey**

* GitHub: [@sourishdey2005](https://github.com/sourishdey2005)
* Live Deployment: [shodhsutra.onrender.com](https://www.google.com/url?sa=E&source=gmail&q=https://shodhsutra.onrender.com)


