# RoBac-Dataset

Romanian National Baccalaureate (*Bacalaureat*) exams and grading rubrics (2008–2027), extracted from official PDFs into JSONL, with a FastAPI + RAG backend and a React + TypeScript + KaTeX frontend.

- **Team:** Radu Daniel-Dumitru, Godeanu Victor, Iorga Iustin-Nicolae, Petcu Andreea-Elena
- **Docs:** [`docs/data-proposal.md`](docs/data-proposal.md), [`docs/Dataset Datasheet.docx`](docs/Dataset%20Datasheet.docx)

## Dataset

| File | Items | Coverage | Rubrics |
| :--- | ---: | :--- | :--- |
| `data/robac_full.jsonl` | 5,548 | 2008–2027, 26 subjects | 5,357 with rubric (96.6%), 191 `null` |
| `data/sample.jsonl` | 52 | Balanced sample (2 per subject across all 26 subjects) | 52 / 52 |
| `data/raw/` | 3,501 PDFs | 3,456 modern (2008–2027) + 45 historical Math (1895–2007) | 1,725 rubric PDFs |

Subjects covered: Mathematics, Computer Science, Romanian Literature, Physics, Chemistry, Biology, History, Geography, Logic, Psychology, Economics, Sociology, Philosophy, English/French/German competency exams, plus Proba E.b mother tongues (Hungarian, German, Serbian, Slovak, Croatian, Turkish, Ukrainian, Italian), Spanish Culture, and Francophone DNL.

## Layout

```text
data/
  sample.jsonl             52-item balanced sample across all 26 subjects
  robac_full.jsonl         Full 5,548-item dataset (built by src/parser.py)
  index/                   Local SQLite vector index (built by src/rag/build_index.py)
  eval/                    Curated 30-query retrieval benchmark (retrieval_benchmark.jsonl)
  raw/                     Raw PDFs (<Subject>/<Profile>/ or <year>/)
docs/
  data-proposal.md         Project proposal and schema
  Dataset Datasheet.docx   Dataset datasheet
src/
  crawler.py               Downloads PDFs from subiecte.ro (default) or edu.ro
  parser.py                Extracts text, strips headers, pairs rubrics, writes JSONL
  models.py                Pydantic v2 BacItem schema and JSONL I/O
  stats.py                 Prints dataset counts and text stats
  baseline.py              TF-IDF + MultinomialNB subject label-consistency baseline
  rag/
    index.py               SQLite vector store (multilingual dense + deterministic TF-IDF fallback)
    build_index.py         CLI to build and persist the local vector index
    eval.py                Reproducible IR benchmark CLI (Hit@K, Recall@K, MRR@K, NDCG@K, OOD AUROC)
  api/
    main.py                FastAPI REST + RAG backend
frontend/                  Vite + React + TypeScript + Tailwind + KaTeX UI
tests/
  test_pipeline.py         Unit tests for models, parser, stats, and baseline
  test_api.py              Pytest FastAPI + RAG endpoint tests
```

## Setup

Python 3.10+ and Node.js 20+ required. Runs entirely on CPU (no dedicated GPU needed):

```bash
git clone https://github.com/dvmizew/RoBac-Dataset.git
cd RoBac-Dataset

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e .

# Optional: multilingual dense embeddings for semantic search
pip install -e ".[embeddings]"

# Optional: OCR for pre-2008 scanned PDFs (--include-historical)
pip install -e ".[ocr]"

# Optional: dev tools (pytest, ruff, mypy)
pip install -e ".[dev]"
```

## Quick Start (One Command)

Run the launcher: on the first run it sets up `.env`, `.venv`, the local SQLite index, `frontend/node_modules`, and (if `LLM_BASE_URL` is configured to localhost) downloads and verifies the local GGUF model. On subsequent runs it performs an instant sanity check and starts the servers directly (waiting for `/health` before launching Vite):

```bash
./start.sh
# Optional flags:
# ./start.sh --setup       # Force re-checking dependencies, index, and local model
# ./start.sh --setup-only  # Run setup/sanity check without starting servers
```

- Frontend: `http://localhost:5173` (`Explorer`, `Search`, `Ask`, and `Stats` tabs, live SSE streaming with collapsible Thinking trace, rubric-based answer practice & AI grading, KaTeX math, diacritic-insensitive highlighting, random practice mode, Markdown/JSON export, light/dark theme, URL sync)
- Backend OpenAPI/Swagger: `http://127.0.0.1:8000/docs`
- Press `Ctrl+C` to stop all running services cleanly (including `llama service stop` to free 100% of model RAM).

## Manual End-to-End Workflow (in Order)

> To try the app immediately on the bundled 52-item `data/sample.jsonl`, skip directly to **Step 3**. Run **Steps 1–2** first if you want to build the full `data/robac_full.jsonl` dataset from official PDFs.

### 1. Crawl Official Exam PDFs (Optional — Full Dataset)

Download PDFs from `subiecte.ro` (default) or `edu.ro` / Wayback Machine into `data/raw/`:

```bash
python -m src.crawler
# Optional alternatives:
# python -m src.crawler --source edu-ro --years 2024 2025 --disciplines Matematica Informatica
# python -m src.crawler --source eb-edu-ro --years 2024 2025 2026
```

### 2. Parse PDFs into JSONL (Optional — Full Dataset)

Extract prompts, strip institutional headers, pair official rubrics, and write `data/robac_full.jsonl`:

```bash
python -m src.parser
# Optional alternatives:
# python -m src.parser --raw-dir data/raw --output data/robac_full.jsonl
# python -m src.parser --include-historical
```

### 3. Build the Local Vector Index

Defaults to `data/robac_full.jsonl` if present, otherwise `data/sample.jsonl`:

```bash
# Uses ROBAC_EMBEDDING_BACKEND from .env (tfidf by default in .env.example), or dense if installed and unset
python -m src.rag.build_index

# Or explicitly force a backend / dataset:
# python -m src.rag.build_index --data data/sample.jsonl --backend tfidf
# python -m src.rag.build_index --backend dense
```

### 4. Configure `.env` and Start the FastAPI + RAG Backend

Copy `.env.example` to `.env` and optionally configure an LLM for `POST /ask` (if neither is set, `/ask` falls back to returning retrieved items and official rubrics):

- **Option A — Local `llama.cpp` (`llama serve` / `llama-server` with Vulkan):** uncomment `LLM_BASE_URL=http://127.0.0.1:8080/v1` and `LLM_MODEL=local` in `.env`. `./start.sh` checks the local cache, downloads `unsloth/gemma-4-E2B-it-GGUF:Q4_K_M` (`--no-mmproj`) if missing, starts `llama serve` (or `llama-server`) with `-ngl 99 -np 1 -c 8192 -ctk q8_0 -ctv q8_0 -fa on --reasoning on --reasoning-format deepseek --reasoning-budget 256`, waits until the model reports `loaded`, auto-repairs on failure, and stops `llama service` on `Ctrl+C`.
- **Option B — OpenRouter:** set `OPENROUTER_API_KEY` in `.env` (defaults to `nvidia/nemotron-3-ultra-550b-a55b:free`, with automatic retry on `openrouter/free` on HTTP errors).

```bash
cp .env.example .env
# Edit .env to configure local llama-server or OpenRouter (optional)

uvicorn src.api.main:app --reload
```

Serves REST endpoints and OpenAPI/Swagger docs at `http://127.0.0.1:8000/docs`.

### 5. Start the React + TypeScript Frontend

Runs on `http://localhost:5173`:

```bash
cd frontend
npm install
npm run dev
```

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status, loaded item count, index backend, and LLM provider |
| `GET` | `/items` | Filterable, paginated exam items (`subject`, `year`, `session`, `has_rubric`, `q`, `limit`, `offset`) |
| `GET` | `/items/random` | Random exam item matching optional filters (`subject`, `year`, `session`, `has_rubric`, `q`) or HTTP `404` |
| `GET` | `/items/{item_id}` | Single exam item (`BacItem`) or HTTP `404` |
| `GET` | `/stats` | Dataset breakdown by subject, year, section, session, and rubric coverage |
| `POST` | `/search` | Semantic search over prompts and rubrics returning top-k items with similarity scores |
| `POST` | `/ask` | RAG endpoint returning a grounded Romanian answer, optional thinking trace, and citations (or offline fallback) |
| `POST` | `/ask/stream` | SSE streaming RAG endpoint (`sources`, `thinking`, `answer`, `done` events) used by the React Ask tab |
| `POST` | `/grade` | Rubric-grounded automated grading (`score`, `max_score`, `verdict`, `correct_points`, `missing_points`, `feedback`, or offline self-grade fallback) |

Optional environment variables: `ROBAC_DATA_PATH`, `ROBAC_INDEX_PATH`, `ROBAC_EMBEDDING_BACKEND` (`tfidf` default in `.env.example`, or `auto` | `dense`), `ROBAC_EMBEDDING_MODEL`, `ROBAC_CORS_ORIGINS`, `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` / `LLM_MAX_PROMPT_CHARS` / `LLM_MAX_TOKENS`, `LLAMA_HF_REPO` / `LLAMA_PORT` / `LLAMA_CTX` / `LLAMA_USE_MTP` / `LLAMA_REASONING` / `LLAMA_REASONING_BUDGET`, `OPENROUTER_API_KEY` / `OPENROUTER_MODEL`, and `VITE_API_URL` (frontend).

## Python API, Stats & Baseline

Load records in Python:

```python
from pathlib import Path
from src.models import load_jsonl

items = load_jsonl(Path("data/sample.jsonl"))
print(items[0].materie, items[0].puncte, items[0].cerinta_text)
```

Dataset stats and baseline label-consistency sanity check:

```bash
python -m src.stats --data data/sample.jsonl
python -m src.baseline --data data/sample.jsonl --eval
python -m src.baseline --data data/sample.jsonl --predict "Calculați derivata funcției f(x) = e^x + x^2."
```

`src/baseline.py` trains a lightweight TF-IDF subject classifier (`materie` from `cerinta_text`, with accent stripping and an out-of-domain check). Because exam subjects use largely disjoint domain vocabularies, its high cross-validation accuracy serves as a **label-consistency sanity check** on parsed records rather than a difficult NLP benchmark.

## Retrieval Evaluation

Evaluate retrieval quality on the curated 30-query Romanian benchmark (`data/eval/retrieval_benchmark.jsonl` — 25 in-domain queries across 13 subjects covering paraphrased, diacritic-free, rubric-seeking, and filtered queries, plus 5 out-of-domain queries):

```bash
python -m src.rag.eval --data data/sample.jsonl --backend tfidf
python -m src.rag.eval --data data/robac_full.jsonl --backend tfidf --show-failures 3
# Compare TF-IDF vs dense (requires pip install -e ".[embeddings]"):
# python -m src.rag.eval --backend all --output eval_report.json
```

Measured `tfidf-word-char-unicode` baseline (exact BEIR / `trec_eval` metrics):

| Corpus | Hit@1 | Hit@5 | Hit@10 | MRR@5 | NDCG@5 | OOD AUROC | p50 Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `data/sample.jsonl` (52 items) | 0.960 | 1.000 | 1.000 | 0.980 | 0.985 | 0.992 | 1.3 ms |
| `data/robac_full.jsonl` (5,425 items) | 0.480 | 0.760 | 0.840 | 0.588 | 0.631 | 1.000 | 24.5 ms |

## Tests & Lint

```bash
ruff check src tests
python -m unittest discover -s tests -p "test_pipeline.py" -v
ROBAC_EMBEDDING_BACKEND=tfidf pytest tests/test_api.py -v

cd frontend
npm run typecheck
npm run build
```

## Example Record

From `data/sample.jsonl`:

```json
{
  "id": "bac_2017_iunie_iulie_informatica_mate-info_s1_ex1",
  "an": 2017,
  "sesiune": "iunie-iulie",
  "materie": "Informatica",
  "profil": "mate-info",
  "sectiune": "Subiectul I",
  "numar_cerinta": "1",
  "context_suport": null,
  "cerinta_text": "Indicați o expresie C/C++ care are valoarea 1 dacă și numai dacă numărul natural memorat \nîn variabila întreagă x are exact o cifră. \n(4p.)\na.\nx%10==x\nb.\nx/10==x\nc.\nx%10==x/10\nd.\n(x%10)/10==x",
  "barem_text": "Răspuns corect: a (4 puncte)",
  "puncte": 4.0,
  "topic_curricular": "Elemente de bază ale limbajului C/C++ și algoritmi"
}
```

## License

- Official exam PDFs: public domain under Romanian Law 544/2001 and Law 8/1996, Art. 9 lit. b.
- Processed dataset: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- Code: [MIT](LICENSE).
