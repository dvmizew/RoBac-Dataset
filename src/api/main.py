"""FastAPI + RAG backend for RoBac-Dataset."""

from __future__ import annotations

import logging
import os
import random
import unicodedata
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.models import BacItem, load_jsonl
from src.rag.index import (
    DEFAULT_INDEX_PATH,
    REPO_ROOT,
    RoBacVectorIndex,
    SearchHit,
    default_data_path,
)
from src.stats import compute_statistics

load_dotenv(REPO_ROOT / ".env", override=False)

logger = logging.getLogger("RoBac.API")

_SYSTEM_PROMPT = "Answer clearly and concisely in English with exact RoBac item ID citations."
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
            or needle in _fold_text(it.topic_curricular)
        ]
    return filtered


def _detect_llm_provider() -> str:
    return "openrouter" if os.getenv("OPENROUTER_API_KEY", "").strip() else "none"


def _build_rag_prompt(question: str, hits: list[SearchHit]) -> str:
    blocks: list[str] = []
    for idx, hit in enumerate(hits, start=1):
        it = hit.item
        rubric = it.barem_text if it.barem_text else "(no official rubric available)"
        context_line = f"\nSupporting context:\n{it.context_suport}" if it.context_suport else ""
        blocks.append(
            f"[{idx}] ID: {it.id} | Subject: {it.materie} | Year: {it.an} ({it.sesiune}) "
            f"| {it.sectiune}, item {it.numar_cerinta} ({it.puncte:g} pts)"
            f"{context_line}\n"
            f"Prompt:\n{it.cerinta_text}\n"
            f"Official rubric:\n{rubric}"
        )

    context_joined = "\n\n---\n\n".join(blocks)
    return (
        "You are an educational assistant for the Romanian National Baccalaureate exam.\n"
        "Answer clearly, concisely, and accurately in English, relying EXCLUSIVELY on the "
        "official exam items and grading rubrics provided below.\n"
        "Cite exact item IDs in square brackets `[ID]`, for example "
        "`[bac_2024_iunie_iulie_matematica_mate_info_s1_ex1]`.\n"
        "If the information is not present in the sources below, state that explicitly.\n\n"
        f"Official RoBac sources:\n{context_joined}\n\n"
        f"User question:\n{question}"
    )


async def _call_openrouter(prompt: str) -> str:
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
                        "temperature": 0.2,
                        "messages": [
                            {"role": "system", "content": _SYSTEM_PROMPT},
                            {"role": "user", "content": prompt},
                        ],
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                return str(data["choices"][0]["message"]["content"]).strip()
            except httpx.HTTPStatusError as exc:
                last_exc = exc
                logger.warning(
                    "OpenRouter model '%s' returned HTTP %s; trying fallback if available.",
                    model,
                    exc.response.status_code,
                )
        assert last_exc is not None
        raise last_exc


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

    index: RoBacVectorIndex | None = None
    if resolved_index.exists():
        try:
            loaded_idx = RoBacVectorIndex.load(resolved_index)
            backend_ok = embedding_backend == "auto" or loaded_idx.backend == embedding_backend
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
                    "Persisted index %s is stale or uses another backend; rebuilding in memory.",
                    resolved_index,
                )
        except Exception as exc:
            logger.warning("Could not load index %s (%s); rebuilding in memory.", resolved_index, exc)

    if index is None:
        index = RoBacVectorIndex.build_from_items(items_sorted, backend=embedding_backend)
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

        prompt = _build_rag_prompt(payload.question, hits)
        try:
            answer = await _call_openrouter(prompt)
            return AskResponse(
                question=payload.question,
                mode="llm",
                provider=provider,
                answer=answer,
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

    return application


app = create_app()
