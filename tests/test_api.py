"""Pytest suite for the RoBac-Dataset FastAPI + RAG backend."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.main import _build_rag_prompt, _extract_completion_text, create_app
from src.models import load_jsonl
from src.rag.index import RoBacVectorIndex, SearchHit

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_PATH = REPO_ROOT / "data" / "sample.jsonl"


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """Create a TestClient backed by sample.jsonl and a deterministic TF-IDF SQLite index."""
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    index_path = tmp_path / "sample_index.sqlite"
    RoBacVectorIndex.build_and_save(
        data_path=SAMPLE_PATH,
        index_path=index_path,
        backend="tfidf",
    )
    app = create_app(
        data_path=SAMPLE_PATH,
        index_path=index_path,
        embedding_backend="tfidf",
    )
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["item_count"] == 52
    assert body["index_ready"] is True
    assert body["index_backend"] == "tfidf"
    assert body["llm_provider"] == "none"


def test_items_pagination_and_filters(client: TestClient) -> None:
    resp = client.get("/items", params={"limit": 5, "offset": 0})
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 52
    assert body["limit"] == 5
    assert body["offset"] == 0
    assert len(body["items"]) == 5

    # Filter by subject
    bio_resp = client.get("/items", params={"subject": "Biologie", "has_rubric": True})
    assert bio_resp.status_code == 200
    bio_body = bio_resp.json()
    assert bio_body["total"] >= 1
    assert all(it["materie"] == "Biologie" for it in bio_body["items"])
    assert all(it["barem_text"] is not None for it in bio_body["items"])

    # Filter by year and session using first returned item
    first = bio_body["items"][0]
    exact_resp = client.get(
        "/items",
        params={"subject": first["materie"], "year": first["an"], "session": first["sesiune"]},
    )
    assert exact_resp.status_code == 200
    assert exact_resp.json()["total"] >= 1

    # Diacritic-insensitive substring filter q
    q_resp = client.get("/items", params={"q": "guanina"})
    assert q_resp.status_code == 200
    assert q_resp.json()["total"] >= 1


def test_random_item_endpoint(client: TestClient) -> None:
    resp = client.get("/items/random", params={"subject": "Biologie"})
    assert resp.status_code == 200
    assert resp.json()["materie"] == "Biologie"

    empty_resp = client.get("/items/random", params={"subject": "NonexistentSubject"})
    assert empty_resp.status_code == 404


def test_get_item_by_id_200_and_404(client: TestClient) -> None:
    list_resp = client.get("/items", params={"limit": 1})
    item_id = list_resp.json()["items"][0]["id"]

    ok_resp = client.get(f"/items/{item_id}")
    assert ok_resp.status_code == 200
    assert ok_resp.json()["id"] == item_id

    missing_resp = client.get("/items/bac_9999_nonexistent_item")
    assert missing_resp.status_code == 404
    assert "not found" in missing_resp.json()["detail"].lower()


def test_stats_endpoint(client: TestClient) -> None:
    resp = client.get("/stats")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 52
    assert body["with_rubric_count"] == 52
    assert body["with_rubric_pct"] == 100.0
    assert "Biologie" in body["by_discipline"]
    assert len(body["by_year"]) >= 1


def test_search_endpoint_returns_ranked_hits(client: TestClient) -> None:
    resp = client.post(
        "/search",
        json={"query": "ADN bicatenar nucleotide guanina", "top_k": 3},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["backend"] == "tfidf"
    assert body["total_hits"] == 3
    scores = [r["score"] for r in body["results"]]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] > 0.0
    # Top hit should be a Biology / DNL Biology item about DNA
    assert any(
        "Biologie" in r["item"]["materie"] or "ADN" in r["item"]["cerinta_text"]
        for r in body["results"]
    )

    # Unmatched gibberish query should return 0 hits (no 0.0-score filler items)
    empty_resp = client.post("/search", json={"query": "zzzyyyxxxqqq999", "top_k": 3})
    assert empty_resp.status_code == 200
    assert empty_resp.json()["total_hits"] == 0


def test_rag_prompt_budget_and_completion_extraction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    items = load_jsonl(SAMPLE_PATH)[:5]
    hits = [SearchHit(item=it, score=0.9) for it in items]
    monkeypatch.setenv("LLM_MAX_PROMPT_CHARS", "3000")
    prompt = _build_rag_prompt("Test question?", hits, provider="local")
    assert len(prompt) < 4500

    assert (
        _extract_completion_text(
            {"choices": [{"message": {"content": None, "reasoning_content": "Fallback text"}}]}
        )
        == "Fallback text"
    )
    with pytest.raises(ValueError):
        _extract_completion_text({"choices": [{"message": {"content": ""}}]})


def test_ask_endpoint_offline_fallback(client: TestClient) -> None:
    resp = client.post(
        "/ask",
        json={"question": "Cum se calculează elasticitatea cererii în funcție de preț?", "top_k": 3},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == "retrieval_fallback"
    assert body["provider"] == "none"
    assert len(body["citations"]) == 3
    assert len(body["sources"]) == 3
    assert body["citations"][0]["item_id"] == body["sources"][0]["item"]["id"]
    assert body["citations"][0]["item_id"] in body["answer"]


def test_ask_stream_endpoint_offline_fallback(client: TestClient) -> None:
    with client.stream(
        "POST",
        "/ask/stream",
        json={"question": "Cum se calculează elasticitatea cererii în funcție de preț?", "top_k": 3},
    ) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        body = "".join(resp.iter_text())
    assert "event: sources" in body
    assert "event: answer" in body
    assert "event: done" in body
