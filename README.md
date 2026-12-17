# RoBac-Eval

Romanian National Baccalaureate (*Bacalaureat*) exams and grading rubrics (2008-2027), extracted from official PDFs into JSONL.

- **Team:** Radu Daniel-Dumitru, Godeanu Victor, Iorga Iustin-Nicolae, Petcu Andreea-Elena
- **Docs:** [`docs/data-proposal.md`](docs/data-proposal.md), [`docs/Dataset Datasheet.docx`](docs/Dataset%20Datasheet.docx)

## Dataset

| File | Items | Coverage | Rubrics |
| :--- | ---: | :--- | :--- |
| `data/robac_full.jsonl` | 5,548 | 2008-2027, 26 subjects | 5,357 with rubric (96.6%), 191 `null` |
| `data/sample.jsonl` | 52 | Balanced sample (2 per subject across all 26 subjects) | 52 / 52 |
| `data/raw/` | 3,501 PDFs | 3,456 modern (2008-2027) + 45 historical Math (1895-2007) | 1,725 rubric PDFs |

Subjects covered: Mathematics, Computer Science, Romanian Literature, Physics, Chemistry, Biology, History, Geography, Logic, Psychology, Economics, Sociology, Philosophy, English/French/German competency exams, plus Proba E.b mother tongues (Hungarian, German, Serbian, Slovak, Croatian, Turkish, Ukrainian, Italian), Spanish Culture, and Francophone DNL.

## Layout

```text
data/
  sample.jsonl           52-item balanced sample across all 26 subjects
  robac_full.jsonl       Full 5,548-item dataset (built by src/parser.py)
  raw/                   Raw PDFs (<Subject>/<Profile>/ or <year>/)
docs/
  data-proposal.md       Project proposal and schema
  Dataset Datasheet.docx Dataset datasheet
src/
  crawler.py             Downloads PDFs from subiecte.ro (default) or edu.ro
  parser.py              Extracts text, strips headers, pairs rubrics, writes JSONL
  models.py              Pydantic v2 BacItem schema and JSONL I/O
  stats.py               Prints dataset counts and text stats
  baseline.py            TF-IDF + LinearSVC subject classifier
tests/
  test_pipeline.py       Unit tests
```

## Setup

Python 3.10+ required:

```bash
git clone https://github.com/dvmizew/RoBac-Dataset.git
cd RoBac-Dataset

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Optional: OCR for pre-2008 scanned PDFs (--include-historical)
pip install -e ".[ocr]"
```

## Usage

Load records in Python:

```python
from pathlib import Path
from src.models import load_jsonl

items = load_jsonl(Path("data/sample.jsonl"))
print(items[0].materie, items[0].puncte, items[0].cerinta_text)
```

Download PDFs (`subiecte.ro` by default, or `edu.ro` / Wayback Machine):

```bash
python -m src.crawler
python -m src.crawler --source edu-ro --years 2024 2025 --disciplines Matematica Informatica
python -m src.crawler --source eb-edu-ro --years 2024 2025 2026
```

Parse PDFs into JSONL:

```bash
python -m src.parser
python -m src.parser --raw-dir data/raw --output data/robac_full.jsonl
python -m src.parser --include-historical
```

Stats, baseline classifier, and tests:

```bash
python -m src.stats --data data/robac_full.jsonl
python -m src.baseline --data data/robac_full.jsonl --eval
python -m src.baseline --data data/robac_full.jsonl --predict "Calculați derivata funcției f(x) = e^x + x^2."
python -m unittest discover tests
```

The TF-IDF + `LinearSVC` baseline predicts `materie` from `cerinta_text` (with accent stripping and an out-of-domain check) and reaches **100.0% (+/- 0.1%)** 5-fold stratified CV on `data/robac_full.jsonl`.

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
