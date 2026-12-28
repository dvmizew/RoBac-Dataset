"""FastAPI + RAG backend for RoBac-Dataset."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import unicodedata
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.models import BacItem, load_jsonl
from src.rag.index import (
    DEFAULT_INDEX_PATH,
    REPO_ROOT,
    RoBacVectorIndex,
    SearchHit,
    _resolve_backend,
    default_data_path,
)
from src.stats import compute_statistics

load_dotenv(REPO_ROOT / ".env", override=False)

logger = logging.getLogger("RoBac.API")

_SYSTEM_PROMPT = (
    "Ești un profesor de Bacalaureat clar, natural și concis. "
    "Răspunde direct în limba română corectă (cu diacritice), pe scurt, ca într-o conversație firească — "
    "fără expresii robotice precum „conform surselor furnizate” sau „pe baza textului”. "
    "Folosește subiectele și baremele primite ca sursă de adevăr pentru cerințe, criterii și răspunsuri exacte, "
    "iar cunoștințele tale din materie pentru a explica clar și corect formulele sau pașii de rezolvare."
)
DEFAULT_OPENROUTER_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
FALLBACK_OPENROUTER_MODEL = "openrouter/free"


class HealthResponse(BaseModel):
    status: str
    item_count: int
    dataset_path: str
    index_ready: bool
    index_backend: str
    index_model: str
    llm_provider: str


class ItemsResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[BacItem]


class StatsResponse(BaseModel):
    total: int
    by_discipline: dict[str, int] = Field(default_factory=dict)
    by_year: dict[str, int] = Field(default_factory=dict)
    by_section: dict[str, int] = Field(default_factory=dict)
    by_session: dict[str, int] = Field(default_factory=dict)
    by_profile: dict[str, int] = Field(default_factory=dict)
    points_total: float = 0.0
    points_mean: float = 0.0
    points_min: float = 0.0
    points_max: float = 0.0
    avg_prompt_words: float = 0.0
    avg_rubric_words: float = 0.0
    max_prompt_words: int = 0
    max_rubric_words: int = 0
    with_context_count: int = 0
    with_context_pct: float = 0.0
    with_rubric_count: int = 0
    with_rubric_pct: float = 0.0


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=50)
    subject: str | None = None
    year: int | None = Field(default=None, ge=1880, le=2030)
    session: str | None = None
    has_rubric: bool | None = None


class SearchResultItem(BaseModel):
    score: float
    item: BacItem


class SearchResponse(BaseModel):
    query: str
    backend: str
    total_hits: int
    results: list[SearchResultItem]


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=15)
    subject: str | None = None
    year: int | None = Field(default=None, ge=1880, le=2030)
    session: str | None = None
    has_rubric: bool | None = None


class Citation(BaseModel):
    item_id: str
    materie: str
    an: int
    sesiune: str
    sectiune: str
    numar_cerinta: str
    score: float
    has_rubric: bool


class AskResponse(BaseModel):
    question: str
    mode: Literal["llm", "retrieval_fallback"]
    provider: str
    answer: str
    thinking: str | None = None
    citations: list[Citation]
    sources: list[SearchResultItem]


@dataclass
class AppState:
    items: list[BacItem]
    items_by_id: dict[str, BacItem]
    index: RoBacVectorIndex
    dataset_path: str
    stats_cache: dict[str, Any]


def _fold_text(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()


def _filter_items(
    items: list[BacItem],
    subject: str | None = None,
    year: int | None = None,
    session: str | None = None,
    has_rubric: bool | None = None,
    q: str | None = None,
) -> list[BacItem]:
    filtered = items
    if subject:
        subj_norm = subject.strip().lower()
        filtered = [it for it in filtered if str(it.materie).lower() == subj_norm]
    if year is not None:
        filtered = [it for it in filtered if it.an == year]
    if session:
        sess_norm = session.strip().lower()
        filtered = [it for it in filtered if str(it.sesiune).lower() == sess_norm]
    if has_rubric is not None:
        filtered = [it for it in filtered if bool(it.barem_text) == has_rubric]
    if q and q.strip():
        needle = _fold_text(q.strip())
        filtered = [
            it
            for it in filtered
            if needle in _fold_text(it.cerinta_text)
            or (it.barem_text is not None and needle in _fold_text(it.barem_text))
            or (it.context_suport is not None and needle in _fold_text(it.context_suport))
            or needle in _fold_text(it.topic_curricular)
        ]
    return filtered


def _detect_llm_provider() -> str:
    if os.getenv("LLM_BASE_URL", "").strip():
        return "local"
    if os.getenv("OPENROUTER_API_KEY", "").strip():
        return "openrouter"
    return "none"


def _truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    if max_chars <= 20:
        return text[:max_chars]
    return text[: max_chars - 16].rstrip() + "... [truncated]"


def _build_rag_prompt(question: str, hits: list[SearchHit], provider: str = "local") -> str:
    default_budget = 10000 if provider == "local" else 24000
    max_total_chars = int(os.getenv("LLM_MAX_PROMPT_CHARS", str(default_budget)))
    per_hit_budget = max(400, max_total_chars // max(1, len(hits)))
    prompt_cap = int(per_hit_budget * 0.50)
    rubric_cap = int(per_hit_budget * 0.42)
    context_cap = max(200, per_hit_budget - prompt_cap - rubric_cap)

    blocks: list[str] = []
    for hit in hits:
        it = hit.item
        cerinta = _truncate_text(it.cerinta_text, prompt_cap)
        rubric_line = (
            f"\nBarem oficial:\n{_truncate_text(it.barem_text, rubric_cap)}"
            if it.barem_text
            else ""
        )
        context_line = (
            f"\nText suport:\n{_truncate_text(it.context_suport, context_cap)}"
            if it.context_suport
            else ""
        )
        blocks.append(
            f"Sursa [{it.id}] | Materie: {it.materie} | An: {it.an} ({it.sesiune}) "
            f"| {it.sectiune}, cerința {it.numar_cerinta} ({it.puncte:g} p.)"
            f"{context_line}\n"
            f"Enunț:\n{cerinta}{rubric_line}"
        )

    context_joined = "\n\n---\n\n".join(blocks)
    return (
        "Răspunde natural, corect și pe scurt în limba română (maxim 6–10 rânduri sau pași scurți).\n"
        "- Integrează informațiile din subiectele și baremele de mai jos fără să copiezi enunțuri întregi.\n"
        "- Explică explicit formula, expresia de cod, comparația sau pașii exacți, verificând calculele "
        "și corectând tacit eventualele greșeli evidente de OCR din surse.\n"
        "- Citează `[bac_...]` în textul normal (nu în `$...$`/`$$...$$`) DOAR pentru sursele care chiar "
        "sprijină afirmația. Nu cita surse din altă materie.\n"
        "- Doar dacă întrebarea nu are nicio legătură cu examenul de Bacalaureat, răspunde într-o singură "
        "propoziție: „Sursele RoBac nu conțin informații pentru această întrebare.”\n\n"
        f"Subiecte și bareme relevante:\n{context_joined}\n\n"
        f"Întrebare: {question}"
    )


def _extract_completion_parts(data: dict[str, Any]) -> tuple[str, str | None]:
    choices = data.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise ValueError("LLM response missing choices")
    msg = choices[0].get("message") or {}
    content = (msg.get("content") or "").strip()
    thinking = (msg.get("reasoning_content") or "").strip() or None
    if not content and thinking:
        content = thinking
        thinking = None
    if not content:
        raise ValueError("LLM returned empty content")
    return content, thinking


def _extract_completion_text(data: dict[str, Any]) -> str:
    content, _ = _extract_completion_parts(data)
    return content


async def _resolve_local_model(client: httpx.AsyncClient, base_url: str) -> str:
    configured = os.getenv("LLM_MODEL", "").strip()
    if configured and configured.lower() not in {"local", "auto"}:
        return configured
    target_hint = os.getenv("LLAMA_HF_REPO", "").strip().lower()
    try:
        resp = await client.get(f"{base_url}/models", timeout=5.0)
        if resp.status_code == 200:
            models = [m for m in resp.json().get("data", []) if isinstance(m, dict) and m.get("id")]
            for m in models:
                status = m.get("status")
                if isinstance(status, dict) and status.get("value") == "loaded":
                    return str(m["id"])
            if target_hint:
                for m in models:
                    if target_hint in str(m["id"]).lower():
                        return str(m["id"])
            if models:
                return str(models[0]["id"])
    except Exception:
        pass
    return os.getenv("LLAMA_HF_REPO", "local").strip() or "local"


def _local_llm_payload(prompt: str, max_tokens: int, stream: bool = False) -> dict[str, Any]:
    reasoning_enabled = os.getenv("LLAMA_REASONING", "on").strip().lower() != "off"
    payload: dict[str, Any] = {
        "temperature": 0.8 if reasoning_enabled else 0.5,
        "top_p": 0.95,
        "top_k": 64,
        "min_p": 0.0,
        "repeat_penalty": 1.0,
        "max_tokens": max_tokens,
        "stream": stream,
        "chat_template_kwargs": {"enable_thinking": reasoning_enabled},
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    }
    if reasoning_enabled:
        budget = int(os.getenv("LLAMA_REASONING_BUDGET", "256"))
        if budget > 0:
            payload["thinking_budget_tokens"] = budget
    return payload


def _sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _call_llm(prompt: str, provider: str) -> tuple[str, str | None]:
    max_tokens = int(os.getenv("LLM_MAX_TOKENS", "1024"))

    if provider == "local":
        base_url = os.getenv("LLM_BASE_URL", "").rstrip("/")
        api_key = os.getenv("LLM_API_KEY", "").strip()
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = _local_llm_payload(prompt, max_tokens, stream=False)
        async with httpx.AsyncClient(timeout=120.0) as client:
            payload["model"] = await _resolve_local_model(client, base_url)
            for attempt in range(4):
                resp = await client.post(
                    f"{base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                )
                if resp.status_code == 503 and attempt < 3:
                    logger.info("Local LLM returned 503 (loading model); retrying in 2s...")
                    await asyncio.sleep(2.0)
                    continue
                if resp.is_error:
                    logger.warning("Local LLM HTTP %s: %s", resp.status_code, resp.text[:300])
                resp.raise_for_status()
                return _extract_completion_parts(resp.json())
            raise RuntimeError("Local LLM remained unavailable after retries")

    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    primary_model = os.getenv("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL).strip()
    base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
    models_to_try = [primary_model]
    if primary_model != FALLBACK_OPENROUTER_MODEL:
        models_to_try.append(FALLBACK_OPENROUTER_MODEL)

    async with httpx.AsyncClient(timeout=60.0) as client:
        last_exc: Exception | None = None
        for model in models_to_try:
            try:
                resp = await client.post(
                    f"{base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": model,
                        "temperature": 0.4,
                        "top_p": 0.95,
                        "max_tokens": max_tokens,
                        "messages": [
                            {"role": "system", "content": _SYSTEM_PROMPT},
                            {"role": "user", "content": prompt},
                        ],
                    },
                )
                resp.raise_for_status()
                return _extract_completion_parts(resp.json())
            except (httpx.HTTPError, ValueError, KeyError) as exc:
                last_exc = exc
                logger.warning(
                    "OpenRouter model '%s' failed (%s); trying fallback if available.",
                    model,
                    exc,
                )
        assert last_exc is not None
        raise last_exc


async def _stream_llm(prompt: str, provider: str) -> AsyncIterator[tuple[str, str]]:
    """Yield ('thinking', delta) and ('answer', delta) tuples from OpenAI-compatible SSE."""
    max_tokens = int(os.getenv("LLM_MAX_TOKENS", "1024"))

    if provider == "local":
        base_url = os.getenv("LLM_BASE_URL", "").rstrip("/")
        api_key = os.getenv("LLM_API_KEY", "").strip()
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = _local_llm_payload(prompt, max_tokens, stream=True)
        timeout = 120.0
    else:
        base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": os.getenv("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL).strip(),
            "temperature": 0.4,
            "top_p": 0.95,
            "max_tokens": max_tokens,
            "stream": True,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        }
        timeout = 60.0

    async with httpx.AsyncClient(timeout=timeout) as client:
        if provider == "local":
            payload["model"] = await _resolve_local_model(client, base_url)
        async with client.stream(
            "POST",
            f"{base_url}/chat/completions",
            headers=headers,
            json=payload,
        ) as resp:
            if resp.is_error:
                body = (await resp.aread()).decode("utf-8", errors="ignore")[:300]
                logger.warning("Stream LLM HTTP %s: %s", resp.status_code, body)
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw or raw == "[DONE]":
                    continue
                try:
                    chunk = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                choices = chunk.get("choices") or []
                if not choices or not isinstance(choices[0], dict):
                    continue
                delta = choices[0].get("delta") or {}
                reasoning_piece = delta.get("reasoning_content")
                if reasoning_piece:
                    yield ("thinking", str(reasoning_piece))
                content_piece = delta.get("content")
                if content_piece:
                    yield ("answer", str(content_piece))


def _format_fallback_answer(hits: list[SearchHit], reason: str | None = None) -> str:
    if not hits:
        return (
            "No relevant exam items were found for your question. "
            "Try rephrasing or clearing active filters."
        )
    header = (
        "Offline mode (no LLM configured) — showing the most relevant Baccalaureate items "
        "and their official rubrics:"
    )
    if reason:
        header = f"LLM unavailable ({reason}) — showing the most relevant items and official rubrics:"

    lines = [header]
    for hit in hits:
        it = hit.item
        snippet = it.cerinta_text.replace("\n", " ").strip()
        if len(snippet) > 180:
            snippet = snippet[:177] + "..."
        rubric_note = "with official rubric" if it.barem_text else "no official rubric"
        lines.append(
            f"- [{it.id}] {it.materie} ({it.an}, {it.sesiune}, {it.sectiune}, {rubric_note}, "
            f"score {hit.score:.2f}): {snippet}"
        )
    return "\n".join(lines)


def _load_state(
    data_path: Path | None = None,
    index_path: Path | None = None,
    embedding_backend: str = "auto",
) -> AppState:
    resolved_data = data_path or default_data_path()
    resolved_index = (
        index_path
        if index_path is not None
        else Path(os.getenv("ROBAC_INDEX_PATH", str(DEFAULT_INDEX_PATH)))
    )

    items = load_jsonl(resolved_data)
    items_sorted = sorted(items, key=lambda it: (-it.an, str(it.materie), it.id))
    items_by_id = {it.id: it for it in items_sorted}

    effective_backend = _resolve_backend(embedding_backend)
    index: RoBacVectorIndex | None = None
    if resolved_index.exists():
        try:
            loaded_idx = RoBacVectorIndex.load(resolved_index)
            backend_ok = loaded_idx.backend == effective_backend
            ids_match = {it.id for it in loaded_idx.items} == set(items_by_id)
            if backend_ok and ids_match:
                index = loaded_idx
                logger.info(
                    "Loaded persisted index from %s (%d items, backend=%s)",
                    resolved_index,
                    len(loaded_idx.items),
                    loaded_idx.backend,
                )
            else:
                logger.info(
                    "Persisted index %s is stale or uses another backend (%s != %s); rebuilding in memory.",
                    resolved_index,
                    loaded_idx.backend,
                    effective_backend,
                )
        except Exception as exc:
            logger.warning("Could not load index %s (%s); rebuilding in memory.", resolved_index, exc)

    if index is None:
        index = RoBacVectorIndex.build_from_items(items_sorted, backend=effective_backend)
        logger.info(
            "Built in-memory index (%d items, backend=%s)",
            len(index.items),
            index.backend,
        )

    stats = compute_statistics(items_sorted)
    if "by_year" in stats:
        stats["by_year"] = {str(k): v for k, v in stats["by_year"].items()}

    return AppState(
        items=items_sorted,
        items_by_id=items_by_id,
        index=index,
        dataset_path=str(resolved_data),
        stats_cache=stats,
    )


def create_app(
    data_path: Path | None = None,
    index_path: Path | None = None,
    embedding_backend: str = "auto",
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.robac = _load_state(
            data_path=data_path,
            index_path=index_path,
            embedding_backend=embedding_backend,
        )
        yield

    application = FastAPI(
        title="RoBac-Dataset API",
        version="0.2.0",
        description=(
            "REST + RAG API for Romanian National Baccalaureate (Bacalaureat) "
            "exam items and official grading rubrics."
        ),
        lifespan=lifespan,
    )

    cors_env = os.getenv(
        "ROBAC_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    )
    allow_origins = [origin.strip() for origin in cors_env.split(",") if origin.strip()]
    application.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _state(request: Request) -> AppState:
        return request.app.state.robac  # type: ignore[no-any-return]

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    def health(request: Request) -> HealthResponse:
        st = _state(request)
        return HealthResponse(
            status="ok",
            item_count=len(st.items),
            dataset_path=st.dataset_path,
            index_ready=len(st.index.items) > 0,
            index_backend=st.index.backend,
            index_model=st.index.model_name,
            llm_provider=_detect_llm_provider(),
        )

    @application.get("/items", response_model=ItemsResponse, tags=["items"])
    def list_items(
        request: Request,
        subject: str | None = Query(default=None, description="Filter by discipline (materie)"),
        year: int | None = Query(default=None, ge=1880, le=2030, description="Filter by exam year"),
        session: str | None = Query(default=None, description="Filter by exam session (sesiune)"),
        has_rubric: bool | None = Query(
            default=None, description="Filter by presence of official rubric (barem_text)"
        ),
        q: str | None = Query(
            default=None,
            max_length=200,
            description="Case- and diacritic-insensitive substring filter over prompt, rubric, and topic",
        ),
        limit: int = Query(default=20, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> ItemsResponse:
        st = _state(request)
        filtered = _filter_items(
            st.items,
            subject=subject,
            year=year,
            session=session,
            has_rubric=has_rubric,
            q=q,
        )
        total = len(filtered)
        page = filtered[offset : offset + limit]
        return ItemsResponse(total=total, limit=limit, offset=offset, items=page)

    @application.get("/items/random", response_model=BacItem, tags=["items"])
    def get_random_item(
        request: Request,
        subject: str | None = Query(default=None, description="Filter by discipline (materie)"),
        year: int | None = Query(default=None, ge=1880, le=2030, description="Filter by exam year"),
        session: str | None = Query(default=None, description="Filter by exam session (sesiune)"),
        has_rubric: bool | None = Query(
            default=None, description="Filter by presence of official rubric (barem_text)"
        ),
        q: str | None = Query(
            default=None,
            max_length=200,
            description="Case- and diacritic-insensitive substring filter",
        ),
    ) -> BacItem:
        st = _state(request)
        filtered = _filter_items(
            st.items,
            subject=subject,
            year=year,
            session=session,
            has_rubric=has_rubric,
            q=q,
        )
        if not filtered:
            raise HTTPException(status_code=404, detail="No items match the selected filters.")
        return random.choice(filtered)

    @application.get("/items/{item_id}", response_model=BacItem, tags=["items"])
    def get_item(request: Request, item_id: str) -> BacItem:
        st = _state(request)
        item = st.items_by_id.get(item_id)
        if item is None:
            raise HTTPException(status_code=404, detail=f"Item not found: {item_id}")
        return item

    @application.get("/stats", response_model=StatsResponse, tags=["stats"])
    def get_stats(request: Request) -> StatsResponse:
        st = _state(request)
        return StatsResponse.model_validate(st.stats_cache)

    @application.post("/search", response_model=SearchResponse, tags=["rag"])
    def search_items(request: Request, payload: SearchRequest) -> SearchResponse:
        st = _state(request)
        hits = st.index.search(
            query=payload.query,
            top_k=payload.top_k,
            subject=payload.subject,
            year=payload.year,
            session=payload.session,
            has_rubric=payload.has_rubric,
        )
        return SearchResponse(
            query=payload.query,
            backend=st.index.backend,
            total_hits=len(hits),
            results=[SearchResultItem(score=h.score, item=h.item) for h in hits],
        )

    @application.post("/ask", response_model=AskResponse, tags=["rag"])
    async def ask_rag(request: Request, payload: AskRequest) -> AskResponse:
        st = _state(request)
        hits = st.index.search(
            query=payload.question,
            top_k=payload.top_k,
            subject=payload.subject,
            year=payload.year,
            session=payload.session,
            has_rubric=payload.has_rubric,
        )
        citations = [
            Citation(
                item_id=h.item.id,
                materie=str(h.item.materie),
                an=h.item.an,
                sesiune=str(h.item.sesiune),
                sectiune=str(h.item.sectiune),
                numar_cerinta=h.item.numar_cerinta,
                score=h.score,
                has_rubric=bool(h.item.barem_text),
            )
            for h in hits
        ]
        sources = [SearchResultItem(score=h.score, item=h.item) for h in hits]

        provider = _detect_llm_provider()
        if provider == "none" or not hits:
            return AskResponse(
                question=payload.question,
                mode="retrieval_fallback",
                provider=provider,
                answer=_format_fallback_answer(hits),
                citations=citations,
                sources=sources,
            )

        prompt = _build_rag_prompt(payload.question, hits, provider=provider)
        try:
            answer, thinking = await _call_llm(prompt, provider)
            return AskResponse(
                question=payload.question,
                mode="llm",
                provider=provider,
                answer=answer,
                thinking=thinking,
                citations=citations,
                sources=sources,
            )
        except Exception as exc:
            logger.warning("LLM provider '%s' failed (%s); using retrieval fallback.", provider, exc)
            return AskResponse(
                question=payload.question,
                mode="retrieval_fallback",
                provider=provider,
                answer=_format_fallback_answer(hits, reason=type(exc).__name__),
                citations=citations,
                sources=sources,
            )

    @application.post("/ask/stream", tags=["rag"])
    async def ask_rag_stream(request: Request, payload: AskRequest) -> StreamingResponse:
        st = _state(request)
        hits = st.index.search(
            query=payload.question,
            top_k=payload.top_k,
            subject=payload.subject,
            year=payload.year,
            session=payload.session,
            has_rubric=payload.has_rubric,
        )
        citations = [
            Citation(
                item_id=h.item.id,
                materie=str(h.item.materie),
                an=h.item.an,
                sesiune=str(h.item.sesiune),
                sectiune=str(h.item.sectiune),
                numar_cerinta=h.item.numar_cerinta,
                score=h.score,
                has_rubric=bool(h.item.barem_text),
            )
            for h in hits
        ]
        sources = [SearchResultItem(score=h.score, item=h.item) for h in hits]
        provider = _detect_llm_provider()

        async def event_stream() -> AsyncIterator[str]:
            initial_mode = "retrieval_fallback" if (provider == "none" or not hits) else "llm"
            yield _sse_event(
                "sources",
                {
                    "mode": initial_mode,
                    "provider": provider,
                    "citations": [c.model_dump(mode="json") for c in citations],
                    "sources": [s.model_dump(mode="json") for s in sources],
                },
            )
            if initial_mode == "retrieval_fallback":
                yield _sse_event("answer", {"delta": _format_fallback_answer(hits)})
                yield _sse_event("done", {"mode": "retrieval_fallback", "provider": provider})
                return

            prompt = _build_rag_prompt(payload.question, hits, provider=provider)
            saw_answer = False
            try:
                async for kind, delta in _stream_llm(prompt, provider):
                    if kind == "answer":
                        saw_answer = True
                    yield _sse_event(kind, {"delta": delta})
                if not saw_answer:
                    raise ValueError("LLM stream produced no answer")
                yield _sse_event("done", {"mode": "llm", "provider": provider})
            except Exception as exc:
                logger.warning(
                    "Streaming LLM provider '%s' failed (%s); using retrieval fallback.",
                    provider,
                    exc,
                )
                if not saw_answer:
                    yield _sse_event(
                        "answer",
                        {"delta": _format_fallback_answer(hits, reason=type(exc).__name__)},
                    )
                yield _sse_event("done", {"mode": "retrieval_fallback", "provider": provider})

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return application


app = create_app()
