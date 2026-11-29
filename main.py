import os
import json
from typing import List
from fastapi import FastAPI, File, UploadFile, Form, Header, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel
from rag_engine import (
    fetch_paper_from_url,
    ingest_document,
    get_session_papers,
    delete_paper,
    reset_session,
    generate_bibtex_export,
    retrieve_hybrid_rrf,
)
from brain import (
    classify_query_intent,
    generate_literature_synthesis,
    generate_methodology_graph,
    stream_research_answer,
)

app = FastAPI(title="ShodhSutra Research Workbench", version="2.0.0")


class QueryPayload(BaseModel):
    query: str


class UrlIngestPayload(BaseModel):
    url: str
    enable_vision: bool = True


def _resolve_session(x_session_id: str | None) -> str:
    return (x_session_id or "default-public-session").strip()[:64]


@app.get("/", response_class=HTMLResponse)
async def serve_workbench():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.get("/api/health")
async def health_check():
    return {
        "status": "online",
        "version": "2.0.0",
        "api_configured": bool(os.environ.get("NVIDIA_API_KEY")),
    }


@app.get("/api/papers")
async def list_corpus(x_session_id: str | None = Header(default=None)):
    sid = _resolve_session(x_session_id)
    return {"papers": get_session_papers(sid)}


@app.post("/api/upload")
async def batch_upload(
    files: List[UploadFile] = File(...),
    enable_vision: bool = Form(True),
    x_session_id: str | None = Header(default=None),
):
    if not os.environ.get("NVIDIA_API_KEY"):
        raise HTTPException(status_code=500, detail="Server NVIDIA_API_KEY is not configured.")
    sid = _resolve_session(x_session_id)

    processed = []
    for f in files:
        if not f.filename:
            continue
        raw = await f.read()
        profile = ingest_document(sid, f.filename, raw, enable_vision=enable_vision)
        processed.append(profile)

    return {"status": "success", "count": len(processed), "papers": get_session_papers(sid)}


@app.post("/api/ingest-url")
async def ingest_from_url(
    payload: UrlIngestPayload,
    x_session_id: str | None = Header(default=None),
):
    if not os.environ.get("NVIDIA_API_KEY"):
        raise HTTPException(status_code=500, detail="Server NVIDIA_API_KEY is not configured.")
    sid = _resolve_session(x_session_id)

    try:
        filename, pdf_bytes, arxiv_meta = await fetch_paper_from_url(payload.url)
        profile = ingest_document(
            sid,
            filename,
            pdf_bytes,
            enable_vision=payload.enable_vision,
            arxiv_meta=arxiv_meta,
        )
        return {"status": "success", "paper": profile, "papers": get_session_papers(sid)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to fetch or parse URL: {exc}")


@app.delete("/api/papers/{filename}")
async def remove_single_paper(filename: str, x_session_id: str | None = Header(default=None)):
    sid = _resolve_session(x_session_id)
    delete_paper(sid, filename)
    return {"status": "deleted", "papers": get_session_papers(sid)}


@app.get("/api/bibtex", response_class=PlainTextResponse)
async def export_bibtex(x_session_id: str | None = Header(default=None)):
    sid = _resolve_session(x_session_id)
    return generate_bibtex_export(sid)


@app.post("/api/synthesize")
async def synthesize_all(x_session_id: str | None = Header(default=None)):
    sid = _resolve_session(x_session_id)
    papers = get_session_papers(sid)
    markdown_report = generate_literature_synthesis(papers)
    mermaid_graph = generate_methodology_graph(papers)
    return {"synthesis": markdown_report, "mermaid": mermaid_graph}


@app.post("/api/clear")
async def clear_all(x_session_id: str | None = Header(default=None)):
    sid = _resolve_session(x_session_id)
    reset_session(sid)
    return {"status": "cleared"}


@app.post("/api/chat")
async def research_chat(payload: QueryPayload, x_session_id: str | None = Header(default=None)):
    sid = _resolve_session(x_session_id)
    papers = get_session_papers(sid)
    if not papers:
        return JSONResponse({"error": "Upload or import at least one research document first."}, status_code=400)

    route = classify_query_intent(payload.query)
    if route == "GLOBAL_SYNTHESIS":
        context = json.dumps(papers, indent=2)
        is_global = True
    else:
        context = retrieve_hybrid_rrf(sid, payload.query, top_k=8)
        is_global = False

    def sse_generator():
        yield f"data: {json.dumps({'type': 'meta', 'route': route})}\n\n"
        for event in stream_research_answer(payload.query, context, is_global=is_global):
            yield f"data: {json.dumps(event)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(sse_generator(), media_type="text/event-stream")
