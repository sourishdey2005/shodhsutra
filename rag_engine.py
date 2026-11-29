import io
import math
import re
import sqlite3
from collections import Counter
import fitz  # PyMuPDF
from docx import Document
from brain import extract_paper_profile, extract_visual_page

DB_PATH = "/tmp/shodhsutra_corpus.db"


def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS papers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT UNIQUE,
            title TEXT,
            year TEXT,
            problem TEXT,
            dataset TEXT,
            methodology TEXT,
            metrics TEXT,
            limitations TEXT,
            page_count INTEGER
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            filename,
            page_num,
            content,
            tokenize='porter unicode61'
        );
        """
    )
    return conn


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


def ingest_document(filename: str, file_bytes: bytes, enable_vision: bool = True) -> dict:
    conn = get_db()
    conn.execute("DELETE FROM papers WHERE filename = ?", (filename,))
    conn.execute("DELETE FROM chunks_fts WHERE filename = ?", (filename,))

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

    for pno, page_text in pages:
        for chunk in _split_chunks(page_text):
            conn.execute(
                "INSERT INTO chunks_fts (filename, page_num, content) VALUES (?, ?, ?)",
                (filename, str(pno), chunk),
            )

    profile = extract_paper_profile(filename, "\n".join(full_text))
    conn.execute(
        """
        INSERT INTO papers (filename, title, year, problem, dataset, methodology, metrics, limitations, page_count)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            filename,
            profile.get("title", filename),
            str(profile.get("year", "N/A")),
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


def get_all_papers() -> list[dict]:
    conn = get_db()
    rows = conn.execute("SELECT * FROM papers ORDER BY id DESC").fetchall()
    return [dict(r) for r in rows]


def delete_paper(filename: str):
    conn = get_db()
    conn.execute("DELETE FROM papers WHERE filename = ?", (filename,))
    conn.execute("DELETE FROM chunks_fts WHERE filename = ?", (filename,))
    conn.commit()


def reset_all():
    conn = get_db()
    conn.executescript("DELETE FROM papers; DELETE FROM chunks_fts;")
    conn.commit()


def retrieve_relevant_chunks(query: str, top_k: int = 8) -> str:
    """BM25 + Multi-Paper Diversity Reranking using SQLite FTS5."""
    conn = get_db()
    tokens = [t for t in re.findall(r"[a-zA-Z0-9]{3,}", query.lower())]

    if not tokens:
        rows = conn.execute("SELECT filename, page_num, content FROM chunks_fts LIMIT ?", (top_k,)).fetchall()
    else:
        fts_expr = " OR ".join(dict.fromkeys(tokens[:14]))
        candidates = conn.execute(
            """
            SELECT filename, page_num, content, bm25(chunks_fts) AS bm25_score
            FROM chunks_fts
            WHERE chunks_fts MATCH ?
            ORDER BY bm25_score
            LIMIT ?
            """,
            (fts_expr, top_k * 3),
        ).fetchall()

        if not candidates:
            candidates = conn.execute("SELECT filename, page_num, content FROM chunks_fts LIMIT ?", (top_k,)).fetchall()

        q_tf = Counter(tokens)
        paper_seen_counts: Counter = Counter()
        reranked = []
        for row in candidates:
            c_tf = Counter(re.findall(r"[a-zA-Z0-9]{3,}", row["content"].lower()))
            overlap = sum(min(q_tf[w], c_tf[w]) for w in q_tf)
            diversity_bonus = 1.0 / (1 + 0.35 * paper_seen_counts[row["filename"]])
            paper_seen_counts[row["filename"]] += 1
            reranked.append((overlap * diversity_bonus, row))

        reranked.sort(key=lambda item: item[0], reverse=True)
        rows = [r for _, r in reranked[:top_k]]

    if not rows:
        return ""

    formatted = []
    for r in rows:
        formatted.append(f"--- EXCERPT [{r['filename']}, p. {r['page_num']}] ---\n{r['content']}")
    return "\n\n".join(formatted)
