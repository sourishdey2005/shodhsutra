import os
import json
import base64
from typing import Generator
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.environ.get("NVIDIA_API_KEY", ""),
)

NANO_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
VL_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
LIGHTNING_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
ULTRA_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"


def _consume_completion_text(completion) -> str:
    """Safely collects final content from a streaming NVIDIA NIM completion."""
    content_parts = []
    for chunk in completion:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        if delta.content is not None:
            content_parts.append(delta.content)
    text = "".join(content_parts).strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[-1].strip()
    return text


def extract_paper_profile(filename: str, text_excerpt: str) -> dict:
    """Brain 1 (Nano-Omni-30B): Fast structured JSON profiling upon upload."""
    prompt = (
        "Analyze this research paper excerpt and return ONLY a valid JSON object with exact keys: "
        '"title", "year", "problem", "dataset", "methodology", "metrics", "limitations". '
        "Keep each value concise (1-2 factual sentences). Return raw JSON only, no markdown fences."
    )
    try:
        completion = client.chat.completions.create(
            model=NANO_MODEL,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": f"Filename: {filename}\n\nExcerpt:\n{text_excerpt[:16000]}"},
            ],
            temperature=0.2,
            top_p=0.95,
            max_tokens=2048,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            stream=True,
        )
        raw = _consume_completion_text(completion)
        raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        return json.loads(raw)
    except Exception:
        return {
            "title": filename.rsplit(".", 1)[0],
            "year": "N/A",
            "problem": "Core research objective indexed from uploaded document.",
            "dataset": "Refer to methodology & experimental setup sections",
            "methodology": "Indexed in full-text corpus",
            "metrics": "Quantitative evaluation results indexed",
            "limitations": "Not explicitly isolated in abstract/summary",
        }


def extract_visual_page(image_bytes: bytes, filename: str, page_num: int) -> str:
    """Brain 2 (Super-VL-120B): Extracts tables, benchmark numbers, and architecture blocks from PDF pages."""
    b64_img = base64.b64encode(image_bytes).decode("utf-8")
    try:
        completion = client.chat.completions.create(
            model=VL_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                f"Inspect page {page_num} of research paper '{filename}'. "
                                "Extract all quantitative table values, benchmark metrics, plot trends, "
                                "and architecture pipeline components. Be factual and concise."
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64_img}"},
                        },
                    ],
                }
            ],
            temperature=0.3,
            top_p=0.95,
            max_tokens=4096,
            seed=42,
            extra_body={"chat_template_kwargs": {"enable_thinking": True}},
            stream=True,
        )
        return _consume_completion_text(completion)
    except Exception:
        return ""


def classify_query_intent(query: str) -> str:
    """Routes global cross-paper literature reviews vs. targeted citation Q&A."""
    q = query.lower()
    global_triggers = [
        "summarize all",
        "compare all",
        "literature review",
        "across all",
        "research gap",
        "comparison matrix",
        "overview of all",
        "synthesize",
        "entire summary",
    ]
    if any(k in q for k in global_triggers):
        return "GLOBAL_SYNTHESIS"
    return "LOCAL_CITATION_QA"


def generate_literature_synthesis(profiles: list[dict]) -> str:
    """Brain 4 (Ultra-550B): Deep cross-paper synthesis, comparison matrix, and research gap analysis."""
    if not profiles:
        return "Upload at least one research document to generate a literature synthesis."

    completion = client.chat.completions.create(
        model=ULTRA_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are ShodhSutra, a senior academic research synthesis engine. Given structured profiles of "
                    "multiple research papers, produce a rigorous, publication-grade literature review in clean Markdown:\n\n"
                    "### 1. Executive Cross-Paper Synthesis\n"
                    "Synthesize how these studies connect chronologically, theoretically, and methodologically.\n\n"
                    "### 2. Comparative Literature Matrix\n"
                    "Render a clean Markdown table with exact columns: "
                    "| Paper | Year | Core Problem | Methodology | Dataset | Key Metrics | Limitations |\n\n"
                    "### 3. Contradictions & Open Research Gaps\n"
                    "Provide 3–5 concrete, actionable research gaps or methodological limitations across the corpus."
                ),
            },
            {"role": "user", "content": f"Corpus Profiles:\n{json.dumps(profiles, indent=2)}"},
        ],
        temperature=0.4,
        top_p=0.95,
        max_tokens=16384,
        extra_body={"chat_template_kwargs": {"enable_thinking": True}, "reasoning_budget": 4096},
        stream=True,
    )
    return _consume_completion_text(completion)


def stream_research_answer(
    query: str,
    context: str,
    is_global: bool = False,
) -> Generator[dict, None, None]:
    """
    Streams both delta.reasoning_content and delta.content cleanly to the UI.
    Uses Brain 3 (Lightning-30B) for fast cited QA and Brain 4 (Ultra-550B) for global synthesis.
    """
    model_id = ULTRA_MODEL if is_global else LIGHTNING_MODEL

    extra_body = (
        {"chat_template_kwargs": {"enable_thinking": True}, "reasoning_budget": 4096}
        if is_global
        else {"chat_template_kwargs": {"enable_thinking": True}, "reasoning_budget": 2048}
    )

    completion = client.chat.completions.create(
        model=model_id,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are ShodhSutra, a citation-strict academic research assistant. "
                    "Answer the user's question strictly using the provided corpus excerpts. "
                    "Cite every factual claim inline using the exact format `[Filename, p. X]`. "
                    "Use clean Markdown headings, bullet points, or comparison tables where appropriate. "
                    "If the uploaded corpus lacks sufficient evidence, explicitly state: "
                    "'Insufficient evidence in the uploaded corpus to answer this claim.'"
                ),
            },
            {"role": "user", "content": f"Retrieved Corpus Context:\n{context}\n\nResearch Question: {query}"},
        ],
        temperature=0.3,
        top_p=0.95,
        max_tokens=16384,
        extra_body=extra_body,
        stream=True,
    )

    for chunk in completion:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta

        reasoning = getattr(delta, "reasoning_content", None)
        if reasoning:
            yield {"type": "thinking", "text": reasoning}

        if delta.content is not None:
            yield {"type": "answer", "text": delta.content}
