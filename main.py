import os
import json
from typing import List
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from pydantic import BaseModel
from rag_engine import (
    ingest_document,
    get_all_papers,
    delete_paper,
    reset_all,
    retrieve_relevant_chunks,
)
from brain import (
    classify_query_intent,
    generate_literature_synthesis,
    stream_research_answer,
)

app = FastAPI(title="ShodhSutra Research Workbench", version="1.0.0")


class QueryPayload(BaseModel):
    query: str


@app.get("/", response_class=HTMLResponse)
async def serve_workbench():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.get("/api/health")
async def health_check():
    return {
        "status": "online",
        "api_configured": bool(os.environ.get("NVIDIA_API_KEY")),
        "paper_count": len(get_all_papers()),
    }


@app.get("/api/papers")
async def list_corpus():
    return {"papers": get_all_papers()}


@app.post("/api/upload")
async def batch_upload(
    files: List[UploadFile] = File(...),
    enable_vision: bool = Form(True),
):
    if not os.environ.get("NVIDIA_API_KEY"):
        raise HTTPException(status_code=500, detail="Server NVIDIA_API_KEY is not configured.")

    processed = []
    for f in files:
        if not f.filename:
            continue
        raw = await f.read()
        profile = ingest_document(f.filename, raw, enable_vision=enable_vision)
        processed.append(profile)

    return {"status": "success", "count": len(processed), "papers": get_all_papers()}


@app.delete("/api/papers/{filename}")
async def remove_single_paper(filename: str):
    delete_paper(filename)
    return {"status": "deleted", "papers": get_all_papers()}


@app.post("/api/synthesize")
async def synthesize_all():
    papers = get_all_papers()
    markdown_report = generate_literature_synthesis(papers)
    return {"synthesis": markdown_report}


@app.post("/api/clear")
async def clear_all():
    reset_all()
    return {"status": "cleared"}


@app.post("/api/chat")
async def research_chat(payload: QueryPayload):
    papers = get_all_papers()
    if not papers:
        return JSONResponse({"error": "Upload at least one research document first."}, status_code=400)

    route = classify_query_intent(payload.query)
    if route == "GLOBAL_SYNTHESIS":
        context = json.dumps(papers, indent=2)
        is_global = True
    else:
        context = retrieve_relevant_chunks(payload.query, top_k=8)
        is_global = False

    def sse_generator():
        yield f"data: {json.dumps({'type': 'meta', 'route': route})}\n\n"
        for event in stream_research_answer(payload.query, context, is_global=is_global):
            yield f"data: {json.dumps(event)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(sse_generator(), media_type="text/event-stream")
