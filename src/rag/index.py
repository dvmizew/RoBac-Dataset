"""Lightweight SQLite-backed vector index with multilingual dense & TF-IDF backends.

- Dense mode uses `sentence-transformers` (default:
  `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`) for Romanian
  semantic similarity, persisting L2-normalized float32 embeddings in SQLite.
- TF-IDF mode provides a fast, deterministic, zero-download fallback using
  word + character n-grams with Unicode accent folding so Romanian queries work
  with or without diacritics.
"""

from __future__ import annotations

import logging
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.models import BacItem, load_jsonl

logger = logging.getLogger("RoBac.RAG.Index")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_INDEX_PATH = REPO_ROOT / "data" / "index" / "robac_index.sqlite"
DEFAULT_DENSE_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

_CEDILLA_TRANSLATION = str.maketrans({"ş": "ș", "Ş": "Ș", "ţ": "ț", "Ţ": "Ț"})


def default_data_path() -> Path:
    env_path = os.getenv("ROBAC_DATA_PATH")
    if env_path:
        return Path(env_path)
    full = REPO_ROOT / "data" / "robac_full.jsonl"
    return full if full.exists() else REPO_ROOT / "data" / "sample.jsonl"


def normalize_romanian_text(text: str) -> str:
    """Normalize legacy cedilla Romanian diacritics to standard comma-below forms."""
    return text.translate(_CEDILLA_TRANSLATION).strip()


def item_to_document(item: BacItem) -> str:
    """Build searchable text representation covering metadata, prompt, and rubric."""
    parts = [
        f"Subject: {item.materie}",
        f"Year: {item.an} ({item.sesiune})",
        f"Profile: {item.profil}",
        f"Section: {item.sectiune}",
        f"Topic: {item.topic_curricular}",
    ]
    if item.context_suport:
        parts.append(f"Context: {item.context_suport}")
    parts.append(f"Prompt: {item.cerinta_text}")
    if item.barem_text:
        parts.append(f"Rubric: {item.barem_text}")
    return normalize_romanian_text("\n".join(parts))


def _dense_available() -> bool:
    try:
        import sentence_transformers  # noqa: F401

        return True
    except ImportError:
        return False


def _resolve_backend(requested: str) -> str:
    mode = (requested or "auto").strip().lower()
    if mode not in {"auto", "dense", "tfidf"}:
        raise ValueError(f"Unsupported backend {requested!r}; use 'auto', 'dense', or 'tfidf'.")
    if mode == "auto":
        env_override = os.getenv("ROBAC_EMBEDDING_BACKEND", "").strip().lower()
        if env_override in {"dense", "tfidf"}:
            mode = env_override
        else:
            mode = "dense" if _dense_available() else "tfidf"
    if mode == "dense" and not _dense_available():
        logger.warning(
            "sentence-transformers is not installed; falling back to deterministic TF-IDF index."
        )
        return "tfidf"
    return mode


@dataclass(frozen=True)
class SearchHit:
    item: BacItem
    score: float


class _TfidfEncoder:
    """Deterministic word + char_wb TF-IDF encoder with Romanian accent folding."""

    def __init__(self, min_df: int = 1) -> None:
        self.word_vec = TfidfVectorizer(
            strip_accents="unicode",
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=min_df,
            max_features=50_000,
            token_pattern=r"(?u)\b\w[\w+]*\b",
        )
        self.char_vec = TfidfVectorizer(
            strip_accents="unicode",
            lowercase=True,
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            min_df=min_df,
            max_features=30_000,
        )

    def fit_transform(self, docs: list[str]) -> csr_matrix:
        if not docs:
            return csr_matrix((0, 0), dtype=np.float32)
        w = self.word_vec.fit_transform(docs)
        c = self.char_vec.fit_transform(docs)
        combined = hstack([w, c], format="csr", dtype=np.float32)
        return normalize(combined, norm="l2", axis=1)

    def transform(self, queries: list[str]) -> csr_matrix:
        w = self.word_vec.transform(queries)
        c = self.char_vec.transform(queries)
        combined = hstack([w, c], format="csr", dtype=np.float32)
        return normalize(combined, norm="l2", axis=1)


class RoBacVectorIndex:
    """In-memory queryable vector index persisted as a single SQLite file."""

    def __init__(
        self,
        items: list[BacItem],
        docs: list[str],
        backend: str,
        model_name: str,
        dense_matrix: np.ndarray | None = None,
        tfidf_encoder: _TfidfEncoder | None = None,
        tfidf_matrix: csr_matrix | None = None,
        dense_model: Any | None = None,
    ) -> None:
        self.items = items
        self.docs = docs
        self.backend = backend
        self.model_name = model_name
        self._dense_matrix = dense_matrix
        self._tfidf_encoder = tfidf_encoder
        self._tfidf_matrix = tfidf_matrix
        self._dense_model = dense_model

    @property
    def dimension(self) -> int:
        if self.backend == "dense" and self._dense_matrix is not None:
            return int(self._dense_matrix.shape[1]) if self._dense_matrix.ndim == 2 else 0
        if self.backend == "tfidf" and self._tfidf_matrix is not None:
            return int(self._tfidf_matrix.shape[1])
        return 0

    def _get_dense_model(self) -> Any:
        if self._dense_model is None:
            from sentence_transformers import SentenceTransformer

            self._dense_model = SentenceTransformer(self.model_name)
        return self._dense_model

    @classmethod
    def build_from_items(
        cls,
        items: list[BacItem],
        backend: str = "auto",
        model_name: str | None = None,
    ) -> RoBacVectorIndex:
        resolved = _resolve_backend(backend)
        docs = [item_to_document(it) for it in items]

        if resolved == "dense":
            chosen_model = model_name or os.getenv("ROBAC_EMBEDDING_MODEL", DEFAULT_DENSE_MODEL)
            from sentence_transformers import SentenceTransformer

            encoder = SentenceTransformer(chosen_model)
            if docs:
                embeddings = encoder.encode(
                    docs,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                ).astype(np.float32)
            else:
                embeddings = np.zeros((0, 0), dtype=np.float32)

            return cls(
                items=items,
                docs=docs,
                backend="dense",
                model_name=chosen_model,
                dense_matrix=embeddings,
                dense_model=encoder,
            )

        tfidf_encoder = _TfidfEncoder(min_df=2 if len(docs) >= 20 else 1)
        tfidf_matrix = tfidf_encoder.fit_transform(docs)
        return cls(
            items=items,
            docs=docs,
            backend="tfidf",
            model_name="tfidf-word-char-unicode",
            tfidf_encoder=tfidf_encoder,
            tfidf_matrix=tfidf_matrix,
        )

    def save(self, index_path: Path) -> None:
        index_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = index_path.with_suffix(".sqlite.tmp")
        if tmp_path.exists():
            tmp_path.unlink()

        conn = sqlite3.connect(tmp_path)
        try:
            conn.execute(
                """
                CREATE TABLE meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE items (
                    idx INTEGER PRIMARY KEY,
                    doc_text TEXT NOT NULL,
                    item_json TEXT NOT NULL,
                    vector BLOB
                )
                """
            )
            conn.executemany(
                "INSERT INTO meta (key, value) VALUES (?, ?)",
                [
                    ("backend", self.backend),
                    ("model_name", self.model_name),
                    ("dimension", str(self.dimension)),
                ],
            )

            docs_to_save = (
                self.docs if len(self.docs) == len(self.items) else [item_to_document(it) for it in self.items]
            )
            item_rows = []
            for idx, (item, doc) in enumerate(zip(self.items, docs_to_save, strict=True)):
                vec_blob: bytes | None = None
                if self.backend == "dense" and self._dense_matrix is not None:
                    vec_blob = np.ascontiguousarray(
                        self._dense_matrix[idx], dtype=np.float32
                    ).tobytes()
                item_rows.append((idx, doc, item.model_dump_json(), vec_blob))

            conn.executemany(
                "INSERT INTO items (idx, doc_text, item_json, vector) VALUES (?, ?, ?, ?)",
                item_rows,
            )
            conn.commit()
        finally:
            conn.close()

        tmp_path.replace(index_path)

    @classmethod
    def load(cls, index_path: Path) -> RoBacVectorIndex:
        if not index_path.exists():
            raise FileNotFoundError(f"Index file not found: {index_path}")

        conn = sqlite3.connect(index_path)
        try:
            meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
            rows = conn.execute(
                "SELECT doc_text, item_json, vector FROM items ORDER BY idx ASC"
            ).fetchall()
        finally:
            conn.close()

        backend = meta.get("backend", "tfidf")
        model_name = meta.get("model_name", "tfidf-word-char-unicode")
        dim = int(meta.get("dimension", "0"))

        items: list[BacItem] = []
        docs: list[str] = []
        vectors: list[np.ndarray] = []

        for doc_text, item_json, vec_blob in rows:
            items.append(BacItem.model_validate_json(item_json))
            docs.append(doc_text)
            if backend == "dense" and vec_blob is not None:
                vectors.append(np.frombuffer(vec_blob, dtype=np.float32))

        if backend == "dense" and _dense_available():
            dense_matrix = (
                np.vstack(vectors).astype(np.float32)
                if vectors
                else np.zeros((0, dim), dtype=np.float32)
            )
            return cls(
                items=items,
                docs=[],
                backend="dense",
                model_name=model_name,
                dense_matrix=dense_matrix,
            )

        if backend == "dense":
            logger.warning(
                "Index was built with dense embeddings but sentence-transformers is not installed; "
                "using TF-IDF fallback at runtime."
            )

        tfidf_encoder = _TfidfEncoder(min_df=2 if len(docs) >= 20 else 1)
        tfidf_matrix = tfidf_encoder.fit_transform(docs)
        return cls(
            items=items,
            docs=[],
            backend="tfidf",
            model_name="tfidf-word-char-unicode",
            tfidf_encoder=tfidf_encoder,
            tfidf_matrix=tfidf_matrix,
        )

    @classmethod
    def build_and_save(
        cls,
        data_path: Path,
        index_path: Path = DEFAULT_INDEX_PATH,
        backend: str = "auto",
        model_name: str | None = None,
    ) -> RoBacVectorIndex:
        items = load_jsonl(data_path)
        index = cls.build_from_items(items=items, backend=backend, model_name=model_name)
        index.save(index_path)
        return index

    def search(
        self,
        query: str,
        top_k: int = 5,
        subject: str | None = None,
        year: int | None = None,
        session: str | None = None,
        has_rubric: bool | None = None,
    ) -> list[SearchHit]:
        """Return top-k items ranked by cosine similarity with optional metadata filters."""
        cleaned = normalize_romanian_text(query)
        if not cleaned or not self.items or top_k <= 0:
            return []

        if self.backend == "dense" and self._dense_matrix is not None:
            model = self._get_dense_model()
            q_vec = model.encode(
                [cleaned],
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )[0].astype(np.float32)
            scores = self._dense_matrix @ q_vec
        elif self._tfidf_encoder is not None and self._tfidf_matrix is not None:
            q_sparse = self._tfidf_encoder.transform([cleaned])
            scores = np.asarray((self._tfidf_matrix @ q_sparse.T).toarray()).ravel()
        else:
            return []

        candidate_indices: list[int] = []
        subject_norm = subject.strip().lower() if subject else None
        session_norm = session.strip().lower() if session else None

        for idx, item in enumerate(self.items):
            if subject_norm and str(item.materie).lower() != subject_norm:
                continue
            if year is not None and item.an != year:
                continue
            if session_norm and str(item.sesiune).lower() != session_norm:
                continue
            if has_rubric is not None and bool(item.barem_text) != has_rubric:
                continue
            candidate_indices.append(idx)

        if not candidate_indices:
            return []

        candidate_scores = scores[candidate_indices]
        order = np.argsort(candidate_scores)[::-1][:top_k]

        hits: list[SearchHit] = []
        for pos in order:
            raw_score = float(candidate_scores[int(pos)])
            if raw_score <= 0.0:
                continue
            item_idx = candidate_indices[int(pos)]
            clamped = round(max(0.0, min(1.0, raw_score)), 4)
            hits.append(SearchHit(item=self.items[item_idx], score=clamped))
        return hits
