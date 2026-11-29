import array
import base64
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

DB_PATH = "/tmp/shodhsutra_v3.db"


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
            raw_pdf BLOB,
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
    current_url = _normalize_url(target_url)
    resp = None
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
        "User-Agent": "Mozilla/5.0 (compatible; ShodhSutra/3.0; +https://shodhsutra.onrender.com)"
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
                if api_resp and api_resp.status_code == 200:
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
    raw_pdf_blob = None

    if lower_name.endswith(".pdf"):
        raw_pdf_blob = file_bytes if len(file_bytes) <= 18_000_000 else None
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
            problem, dataset, methodology, metrics, limitations, page_count, raw_pdf
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
            raw_pdf_blob,
        ),
    )
    conn.commit()
    return profile


def get_session_papers(session_id: str) -> list[dict]:
    conn = get_db()
    rows = conn.execute(
        """
        SELECT id, session_id, filename, title, authors, venue, year, doi,
               problem, dataset, methodology, metrics, limitations, page_count
        FROM papers
        WHERE session_id = ?
        ORDER BY id DESC
        """,
        (session_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def get_paper_with_keyed_bibtex(session_id: str) -> list[dict]:
    """Attaches deterministic BibTeX cite_keys (matching generate_bibtex_export) to each paper."""
    papers = get_session_papers(session_id)
    keyed = []
    for idx, p in enumerate(papers, start=1):
        first_author = re.sub(r"[^a-zA-Z]", "", (p.get("authors") or "author").split(",")[0].split()[0]).lower() or "author"
        year = re.sub(r"[^0-9]", "", str(p.get("year") or "2025")) or "2025"
        item = dict(p)
        item["cite_key"] = f"{first_author}{year}_p{idx}"
        keyed.append(item)
    return keyed


def generate_bibtex_export(session_id: str) -> str:
    keyed_papers = get_paper_with_keyed_bibtex(session_id)
    if not keyed_papers:
        return "% No papers indexed in current session."
    entries = []
    for p in keyed_papers:
        doi_line = f"  doi       = {{{p['doi']}}},\n" if p.get("doi") else ""
        entries.append(
            f"@article{{{p['cite_key']},\n"
            f"  title     = {{{p.get('title', p['filename'])}}},\n"
            f"  author    = {{{p.get('authors', 'Unknown Author')}}},\n"
            f"  journal   = {{{p.get('venue', 'Preprint')}}},\n"
            f"  year      = {{{p.get('year', '2025')}}},\n"
            f"{doi_line}"
            f"  note      = {{Indexed via ShodhSutra}}\n"
            f"}}"
        )
    return "\n\n".join(entries)


def inspect_citation_evidence(session_id: str, filename: str, page_num: int) -> dict:
    """Retrieves exact verbatim chunks and renders a PNG snapshot of the cited PDF page."""
    conn = get_db()
    # Fuzzy match filename in case citation omitted extension or had slight casing difference
    paper_row = conn.execute(
        "SELECT filename, title, raw_pdf FROM papers WHERE session_id = ? AND (filename = ? OR filename LIKE ?)",
        (session_id, filename, f"%{filename}%"),
    ).fetchone()

    resolved_name = paper_row["filename"] if paper_row else filename
    chunk_rows = conn.execute(
        "SELECT content FROM chunks WHERE session_id = ? AND filename = ? AND page_num = ? ORDER BY id ASC",
        (session_id, resolved_name, page_num),
    ).fetchall()

    excerpts = [r["content"] for r in chunk_rows]
    page_image_b64 = None

    if paper_row and paper_row["raw_pdf"] and page_num >= 1:
        try:
            doc = fitz.open(stream=paper_row["raw_pdf"], filetype="pdf")
            if page_num <= len(doc):
                pix = doc[page_num - 1].get_pixmap(dpi=130)
                page_image_b64 = base64.b64encode(pix.tobytes("png")).decode("utf-8")
        except Exception:
            page_image_b64 = None

    return {
        "filename": resolved_name,
        "title": paper_row["title"] if paper_row else resolved_name,
        "page_num": page_num,
        "excerpts": excerpts,
        "page_image_b64": page_image_b64,
    }


def get_paper_excerpts_for_blueprint(session_id: str, filename: str) -> tuple[dict | None, str]:
    conn = get_db()
    paper = conn.execute(
        """
        SELECT filename, title, authors, venue, year, problem, dataset, methodology, metrics, limitations
        FROM papers WHERE session_id = ? AND filename = ?
        """,
        (session_id, filename),
    ).fetchone()
    if not paper:
        return None, ""
    chunks = conn.execute(
        "SELECT page_num, content FROM chunks WHERE session_id = ? AND filename = ? ORDER BY id ASC LIMIT 14",
        (session_id, filename),
    ).fetchall()
    combined = "\n\n".join(f"[p. {c['page_num']}] {c['content']}" for c in chunks)
    return dict(paper), combined


async def discover_semantic_scholar_papers(session_id: str) -> dict:
    """Queries Semantic Scholar Graph API to snowball foundational references & newer citing papers."""
    papers = get_session_papers(session_id)
    if not papers:
        return {"foundational": [], "follow_up": []}

    foundational = []
    follow_up = []
    seen_titles = {p["title"].lower().strip() for p in papers if p.get("title")}
    headers = {"User-Agent": "ShodhSutra-ResearchWorkbench/3.0"}

    async with httpx.AsyncClient(timeout=20.0) as http:
        for p in papers[:2]:
            query_str = p.get("doi") or p.get("title") or ""
            if not query_str:
                continue
            try:
                search_url = (
                    f"https://api.semanticscholar.org/graph/v1/paper/search"
                    f"?query={httpx.QueryParams({'q': query_str})['q']}&limit=1"
                    f"&fields=title,references.title,references.year,references.authors,references.externalIds,references.openAccessPdf,"
                    f"citations.title,citations.year,citations.authors,citations.externalIds,citations.openAccessPdf"
                )
                resp = await http.get(search_url, headers=headers)
                if resp.status_code != 200:
                    continue
                items = resp.json().get("data", [])
                if not items:
                    continue
                top_hit = items[0]

                for ref in (top_hit.get("references") or [])[:15]:
                    t = (ref.get("title") or "").strip()
                    if not t or t.lower() in seen_titles:
                        continue
                    ext = ref.get("externalIds") or {}
                    oa = (ref.get("openAccessPdf") or {}).get("url")
                    arxiv_id = ext.get("ArXiv")
                    ingest_url = f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else oa
                    if not ingest_url:
                        continue
                    seen_titles.add(t.lower())
                    authors = ", ".join(a.get("name", "") for a in (ref.get("authors") or [])[:3])
                    foundational.append({
                        "title": t,
                        "year": ref.get("year") or "N/A",
                        "authors": authors or "Authors listed on arXiv/OA",
                        "url": ingest_url,
                        "source": f"arXiv:{arxiv_id}" if arxiv_id else "Open-Access PDF",
                    })
                    if len(foundational) >= 5:
                        break

                for cit in (top_hit.get("citations") or [])[:15]:
                    t = (cit.get("title") or "").strip()
                    if not t or t.lower() in seen_titles:
                        continue
                    ext = cit.get("externalIds") or {}
                    oa = (cit.get("openAccessPdf") or {}).get("url")
                    arxiv_id = ext.get("ArXiv")
                    ingest_url = f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else oa
                    if not ingest_url:
                        continue
                    seen_titles.add(t.lower())
                    authors = ", ".join(a.get("name", "") for a in (cit.get("authors") or [])[:3])
                    follow_up.append({
                        "title": t,
                        "year": cit.get("year") or "N/A",
                        "authors": authors or "Authors listed on arXiv/OA",
                        "url": ingest_url,
                        "source": f"arXiv:{arxiv_id}" if arxiv_id else "Open-Access PDF",
                    })
                    if len(follow_up) >= 5:
                        break
            except Exception:
                continue

    return {"foundational": foundational[:5], "follow_up": follow_up[:5]}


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


def retrieve_hybrid_rrf(session_id: str, query: str, top_k: int = 8) -> str:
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
