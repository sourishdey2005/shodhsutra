import array
import io
import math
import re
import sqlite3
import xml.etree.ElementTree as ET
from collections import Counter
import fitz  # PyMuPDF
import httpx
from docx import Document
from brain import extract_paper_profile, extract_visual_page, get_embedding

DB_PATH = "/tmp/shodhsutra_v2.db"


def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS papers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            filename TEXT NOT NULL,
            title TEXT,
            authors TEXT,
            venue TEXT,
            year TEXT,
            doi TEXT,
            problem TEXT,
            dataset TEXT,
            methodology TEXT,
            metrics TEXT,
            limitations TEXT,
            page_count INTEGER,
            UNIQUE(session_id, filename)
        );
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            filename TEXT NOT NULL,
            page_num INTEGER NOT NULL,
            content TEXT NOT NULL,
            embedding BLOB
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            chunk_id UNINDEXED,
            session_id UNINDEXED,
            filename,
            page_num,
            content,
            tokenize='porter unicode61'
        );
        """
    )
    return conn


def _pack_vector(vec: list[float] | None) -> bytes | None:
    if not vec:
        return None
    return array.array("f", vec).tobytes()


def _unpack_vector(blob: bytes | None) -> list[float] | None:
    if not blob:
        return None
    arr = array.array("f")
    arr.frombytes(blob)
    return list(arr)


def _cosine_similarity(v1: list[float], v2: list[float]) -> float:
    if len(v1) != len(v2):
        return 0.0
    dot = sum(a * b for a, b in zip(v1, v2))
    norm1 = math.sqrt(sum(a * a for a in v1))
    norm2 = math.sqrt(sum(b * b for b in v2))
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0
    return dot / (norm1 * norm2)


def _split_chunks(text: str, size: int = 1200, overlap: int = 200) -> list[str]:
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    chunks = []
    pos = 0
    while pos < len(normalized):
        chunks.append(normalized[pos : pos + size])
        pos += size - overlap
    return chunks


def _normalize_url(raw_url: str) -> str:
    u = raw_url.strip()
    if u.startswith("//"):
        return f"https:{u}"
    bare_arxiv = re.match(r"^(?:arxiv:)?([0-9]{4}\.[0-9]{4,5}(?:v[0-9]+)?)$", u, re.I)
    if bare_arxiv:
        return f"https://arxiv.org/abs/{bare_arxiv.group(1)}"
    if not u.lower().startswith(("http://", "https://")):
        return f"https://{u}"
    return u


async def _safe_get(http: httpx.AsyncClient, target_url: str, headers: dict) -> httpx.Response:
    """Follows redirects manually while guaranteeing every redirect URL has an https:// scheme."""
    current_url = _normalize_url(target_url)
    for _ in range(6):
        resp = await http.get(current_url, headers=headers, follow_redirects=False)
        if resp.status_code in (301, 302, 303, 307, 308):
            loc = resp.headers.get("location", "").strip()
            if not loc:
                break
            if loc.startswith("/"):
                parsed = httpx.URL(current_url)
                current_url = f"{parsed.scheme}://{parsed.host}{loc}"
            else:
                current_url = _normalize_url(loc)
            continue
        return resp
    return resp


async def fetch_paper_from_url(url: str) -> tuple[str, bytes, dict | None]:
    """Fetches a PDF directly from a bare arXiv ID, arXiv abs/pdf link, or any direct PDF URL."""
    clean_url = _normalize_url(url)
    arxiv_match = re.search(
        r"arxiv\.org/(?:abs|pdf)/([0-9]+\.[0-9]+(?:v[0-9]+)?|[a-z\-]+/[0-9]+)",
        clean_url,
        re.I,
    )

    arxiv_meta = None
    pdf_url = clean_url
    filename = clean_url.split("/")[-1].split("?")[0] or "remote_paper.pdf"
    if not filename.lower().endswith(".pdf"):
        filename += ".pdf"

    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; ShodhSutra/2.0; +https://shodhsutra.onrender.com)"
    }

    async with httpx.AsyncClient(timeout=30.0) as http:
        if arxiv_match:
            arxiv_id = arxiv_match.group(1).removesuffix(".pdf")
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
            filename = f"arXiv_{arxiv_id}.pdf"
            try:
                api_resp = await _safe_get(
                    http,
                    f"https://export.arxiv.org/api/query?id_list={arxiv_id}",
                    headers=headers,
                )
                if api_resp.status_code == 200:
                    root = ET.fromstring(api_resp.text)
                    ns = {"atom": "http://www.w3.org/2005/Atom"}
                    entry = root.find("atom:entry", ns)
                    if entry is not None:
                        title_el = entry.find("atom:title", ns)
                        pub_el = entry.find("atom:published", ns)
                        authors = [
                            a.find("atom:name", ns).text.strip()
                            for a in entry.findall("atom:author", ns)
                            if a.find("atom:name", ns) is not None and a.find("atom:name", ns).text
                        ]
                        arxiv_meta = {
                            "arxiv_id": arxiv_id,
                            "title": (
                                re.sub(r"\s+", " ", title_el.text).strip()
                                if title_el is not None and title_el.text
                                else filename
                            ),
                            "authors": " and ".join(authors) if authors else "Unknown Author",
                            "year": pub_el.text[:4] if pub_el is not None and pub_el.text else "N/A",
                        }
            except Exception:
                pass

        pdf_resp = await _safe_get(http, pdf_url, headers=headers)
        pdf_resp.raise_for_status()
        return filename, pdf_resp.content, arxiv_meta


def ingest_document(
    session_id: str,
    filename: str,
    file_bytes: bytes,
    enable_vision: bool = True,
    arxiv_meta: dict | None = None,
) -> dict:
    conn = get_db()
    conn.execute("DELETE FROM papers WHERE session_id = ? AND filename = ?", (session_id, filename))
    conn.execute("DELETE FROM chunks WHERE session_id = ? AND filename = ?", (session_id, filename))
    conn.execute("DELETE FROM chunks_fts WHERE session_id = ? AND filename = ?", (session_id, filename))

    pages: list[tuple[int, str]] = []
    full_text: list[str] = []
    lower_name = filename.lower()

    if lower_name.endswith(".pdf"):
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        page_count = len(doc)
        vl_calls = 0
        for idx, page in enumerate(doc):
            pno = idx + 1
            text = page.get_text("text") or ""
            has_figures = len(page.get_images()) > 0
            is_scanned = len(text.strip()) < 220
            if enable_vision and vl_calls < 2 and (has_figures or is_scanned):
                pix = page.get_pixmap(dpi=120)
                visual_summary = extract_visual_page(pix.tobytes("png"), filename, pno)
                if visual_summary:
                    text += f"\n[Visual & Table Extraction, Page {pno}]: {visual_summary}"
                    vl_calls += 1
            pages.append((pno, text))
            full_text.append(text)

    elif lower_name.endswith(".docx"):
        doc = Document(io.BytesIO(file_bytes))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for tbl in doc.tables:
            for row in tbl.rows:
                row_txt = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_txt:
                    paragraphs.append(row_txt)

        words = " ".join(paragraphs).split()
        page_count = max(1, math.ceil(len(words) / 450))
        for pno in range(1, page_count + 1):
            segment = " ".join(words[(pno - 1) * 450 : pno * 450])
            pages.append((pno, segment))
            full_text.append(segment)

    else:
        text = file_bytes.decode("utf-8", errors="ignore")
        page_count = 1
        pages.append((1, text))
        full_text.append(text)

    chunk_counter = 0
    for pno, page_text in pages:
        for chunk in _split_chunks(page_text):
            vec_blob = None
            if chunk_counter < 24:
                emb = get_embedding(chunk, input_type="passage")
                vec_blob = _pack_vector(emb)
            cur = conn.execute(
                "INSERT INTO chunks (session_id, filename, page_num, content, embedding) VALUES (?, ?, ?, ?, ?)",
                (session_id, filename, pno, chunk, vec_blob),
            )
            conn.execute(
                "INSERT INTO chunks_fts (chunk_id, session_id, filename, page_num, content) VALUES (?, ?, ?, ?, ?)",
                (str(cur.lastrowid), session_id, filename, str(pno), chunk),
            )
            chunk_counter += 1

    profile = extract_paper_profile(filename, "\n".join(full_text), arxiv_meta=arxiv_meta)
    conn.execute(
        """
        INSERT INTO papers (
            session_id, filename, title, authors, venue, year, doi,
            problem, dataset, methodology, metrics, limitations, page_count
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            session_id,
            filename,
            profile.get("title", filename),
            profile.get("authors", "Unknown Author"),
            profile.get("venue", "Manuscript"),
            str(profile.get("year", "N/A")),
            profile.get("doi", ""),
            profile.get("problem", ""),
            profile.get("dataset", ""),
            profile.get("methodology", ""),
            profile.get("metrics", ""),
            profile.get("limitations", ""),
            page_count,
        ),
    )
    conn.commit()
    return profile


def get_session_papers(session_id: str) -> list[dict]:
    conn = get_db()
    rows = conn.execute("SELECT * FROM papers WHERE session_id = ? ORDER BY id DESC", (session_id,)).fetchall()
    return [dict(r) for r in rows]


def delete_paper(session_id: str, filename: str):
    conn = get_db()
    conn.execute("DELETE FROM papers WHERE session_id = ? AND filename = ?", (session_id, filename))
    conn.execute("DELETE FROM chunks WHERE session_id = ? AND filename = ?", (session_id, filename))
    conn.execute("DELETE FROM chunks_fts WHERE session_id = ? AND filename = ?", (session_id, filename))
    conn.commit()


def reset_session(session_id: str):
    conn = get_db()
    conn.execute("DELETE FROM papers WHERE session_id = ?", (session_id,))
    conn.execute("DELETE FROM chunks WHERE session_id = ?", (session_id,))
    conn.execute("DELETE FROM chunks_fts WHERE session_id = ?", (session_id,))
    conn.commit()


def generate_bibtex_export(session_id: str) -> str:
    papers = get_session_papers(session_id)
    if not papers:
        return "% No papers indexed in current session."
    entries = []
    for idx, p in enumerate(papers, start=1):
        first_author = re.sub(r"[^a-zA-Z]", "", (p.get("authors") or "author").split(",")[0].split()[0]).lower()
        year = re.sub(r"[^0-9]", "", str(p.get("year") or "2025")) or "2025"
        cite_key = f"{first_author}{year}_p{idx}"
        doi_line = f"  doi       = {{{p['doi']}}},\n" if p.get("doi") else ""
        entries.append(
            f"@article{{{cite_key},\n"
            f"  title     = {{{p.get('title', p['filename'])}}},\n"
            f"  author    = {{{p.get('authors', 'Unknown Author')}}},\n"
            f"  journal   = {{{p.get('venue', 'Preprint')}}},\n"
            f"  year      = {{{year}}},\n"
            f"{doi_line}"
            f"  note      = {{Indexed via ShodhSutra}}\n"
            f"}}"
        )
    return "\n\n".join(entries)


def retrieve_hybrid_rrf(session_id: str, query: str, top_k: int = 8) -> str:
    """
    Hybrid Dense (NVIDIA NIM nv-embedqa-e5-v5) + Sparse (SQLite FTS5 BM25)
    fused via Reciprocal Rank Fusion (RRF) with cross-paper diversity balancing.
    """
    conn = get_db()
    all_session_chunks = conn.execute(
        "SELECT id, filename, page_num, content, embedding FROM chunks WHERE session_id = ?",
        (session_id,),
    ).fetchall()

    if not all_session_chunks:
        return ""

    chunk_map = {row["id"]: row for row in all_session_chunks}
    rrf_scores: dict[int, float] = {row["id"]: 0.0 for row in all_session_chunks}
    rrf_k = 60.0

    # 1. Sparse BM25 Ranking via SQLite FTS5
    tokens = [t for t in re.findall(r"[a-zA-Z0-9]{3,}", query.lower())]
    if tokens:
        fts_expr = " OR ".join(dict.fromkeys(tokens[:14]))
        bm25_rows = conn.execute(
            """
            SELECT CAST(chunk_id AS INTEGER) AS cid
            FROM chunks_fts
            WHERE session_id = ? AND chunks_fts MATCH ?
            ORDER BY bm25(chunks_fts)
            LIMIT 25
            """,
            (session_id, fts_expr),
        ).fetchall()
        for rank_idx, r in enumerate(bm25_rows):
            cid = r["cid"]
            if cid in rrf_scores:
                rrf_scores[cid] += 1.0 / (rrf_k + rank_idx + 1)

    # 2. Dense Semantic Ranking via NVIDIA NIM Embeddings
    q_vec = get_embedding(query, input_type="query")
    if q_vec:
        dense_scored = []
        for row in all_session_chunks:
            c_vec = _unpack_vector(row["embedding"])
            if c_vec:
                sim = _cosine_similarity(q_vec, c_vec)
                dense_scored.append((sim, row["id"]))
        dense_scored.sort(key=lambda x: x[0], reverse=True)
        for rank_idx, (_, cid) in enumerate(dense_scored[:25]):
            rrf_scores[cid] += 1.0 / (rrf_k + rank_idx + 1)

    # 3. Sort by fused RRF score + mild multi-paper diversity penalty
    sorted_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)
    paper_counts: Counter = Counter()
    final_reranked = []
    for cid in sorted_ids[: top_k * 3]:
        row = chunk_map[cid]
        diversity_weight = 1.0 / (1.0 + 0.3 * paper_counts[row["filename"]])
        paper_counts[row["filename"]] += 1
        final_reranked.append((rrf_scores[cid] * diversity_weight, row))

    final_reranked.sort(key=lambda x: x[0], reverse=True)
    selected_rows = [r for _, r in final_reranked[:top_k]]

    blocks = [
        f"--- EXCERPT [{r['filename']}, p. {r['page_num']}] ---\n{r['content']}"
        for r in selected_rows
    ]
    return "\n\n".join(blocks)
