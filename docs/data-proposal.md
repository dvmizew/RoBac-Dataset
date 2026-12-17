# RoBac-Eval: Dataset Proposal

**Team:** Radu Daniel-Dumitru, Godeanu Victor, Iorga Iustin-Nicolae, Petcu Andreea-Elena  
**Repo:** https://github.com/dvmizew/RoBac-Dataset  
**Sample:** [`data/sample.jsonl`](../data/sample.jsonl) (52 items)

## 1. Motivation

RoBac-Eval pairs Romanian National Baccalaureate exam problems with their official grading rubrics (*bareme*) across 26 subjects (2008-2027), stored as JSONL.

Existing Romanian NLP datasets (LiRo, Ro-STS, CoNLL-Ro) cover news, reviews, and NER. None cover high-school math, C/C++ algorithms, or rubric-based grading. Official exams are published only as separate PDFs:

1. Statements (`*_var_*.pdf`) and rubrics (`*_bar_*.pdf`) are separate files with no link between exercises and grading steps.
2. PDFs include repeated ministry headers, rules, and page numbers.
3. Metadata (year, session, subject, track, section, points) is buried in filenames and page headings.

Who can use it:
- **Researchers:** evaluating LLMs on Romanian math, code tracing, reading comprehension, and rubric-based grading.
- **EdTech / students / teachers:** searching past exam problems by subject, track, year, or section and checking official point breakdowns.

## 2. Sources, Size, and License

**Sources:**
- `subiecte.ro` (default `--source subiecte-ro`): 2008-2027 archive across 16 core subjects (13 written subjects + English, French, German competency exams), saved in `data/raw/<Subject>/<Profile>/`.
- `subiecte.edu.ro` + Wayback Machine (`--source edu-ro`, `--source eb-edu-ro`): 2012-2026 official CNPEE ZIPs for the 13 written subjects, Proba E.b mother tongues (Hungarian, German, Serbian, Slovak, Croatian, Turkish, Ukrainian, Italian), Spanish Culture, and Francophone DNL.
- `sorinborodi.ro` (optional `--include-historical`): 45 older Mathematics PDFs (1895-2007) in `data/raw/Matematica/istoric/`, parsed with RapidOCR when enabled.

**Size:**
- `data/raw/`: 3,501 PDFs (~460 MB)
- `data/robac_full.jsonl`: 5,548 items (~15 MB); 5,357 (96.6%) with official rubrics, 191 (3.4%) `null`
- `data/sample.jsonl`: 52 balanced items (2 per subject across all 26 subjects), all with rubrics

**License:**
- Source PDFs: public domain under Romanian Law 544/2001 and Law 8/1996, Art. 9 lit. b.
- Processed dataset: CC BY-SA 4.0.
- Code: MIT.

## 3. Privacy

No personal data. All records come from nationwide blank exam sheets and official grading keys (no student answers, names, grades, or schools).

## 4. Schema

Each JSONL line matches `BacItem` in [`src/models.py`](../src/models.py):

| Field | Type | Description |
| :--- | :--- | :--- |
| `id` | `str` | Unique slug starting with `bac_` (no spaces) |
| `an` | `int` | Exam year (`1880`-`2030`) |
| `sesiune` | `str` | Session (`iunie-iulie`, `august-septembrie`, `simulare`, `modele`, `sesiunea-speciala`, `antrenament`, `model-scris`, `model-oral`, `model-ascultare`) |
| `materie` | `str` | Subject (26 disciplines: 13 core written + 3 foreign languages + 8 mother tongues + Spanish Culture + Francophone DNL) |
| `profil` | `str` | Track or variant (`mate-info`, `stiinte-ale-naturii`, `tehnologic`, `real`, `umanist`, `vocational`, `pedagogic`, `general`, `anatomie`, `vegetala-si-animala`, `organica`, `anorganica`, `teoretic`) |
| `sectiune` | `str` | Section (`Subiectul I`-`III`, or Physics `Subiectul A`-`D`) |
| `numar_cerinta` | `str` | Exercise label (e.g. `1`, `Subiectul I.A.1`, `S1`) |
| `context_suport` | `str \| null` | Optional reading passage or shared setup |
| `cerinta_text` | `str` | Cleaned problem text (min length 3) |
| `barem_text` | `str \| null` | Official rubric text, or `null` if unavailable |
| `puncte` | `float` | Point value (`0 < puncte <= 100`) |
| `topic_curricular` | `str` | Topic label (min length 2) |

### Examples (from `data/sample.jsonl`)

Mathematics (2026, mate-info):

```json
{
  "id": "bac_2026_iunie_iulie_matematica_mate-info_s1_ex1",
  "an": 2026,
  "sesiune": "iunie-iulie",
  "materie": "Matematica",
  "profil": "mate-info",
  "sectiune": "Subiectul I",
  "numar_cerinta": "1",
  "context_suport": null,
  "cerinta_text": "Se consideră numărul complex z = 3 − i . Arătați că z (z + 2i) = 10.",
  "barem_text": "z (z + 2i) = (3 − i)(3 + i) = 9 − i^2 = 2p\n= 9 −−(1) =10 3p",
  "puncte": 5.0,
  "topic_curricular": "Algebră - Numere complexe și logaritmi"
}
```

Computer Science (2017, mate-info):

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

Romanian Literature (2026, real):

```json
{
  "id": "bac_2026_iunie_iulie_romana_real_s1_b",
  "an": 2026,
  "sesiune": "iunie-iulie",
  "materie": "Limba si literatura romana",
  "profil": "real",
  "sectiune": "Subiectul I",
  "numar_cerinta": "Subiectul I.B",
  "context_suport": null,
  "cerinta_text": "Redactează un text de minimum 150 de cuvinte, în care să argumentezi dacă pregătirea pentru un \nexamen impune sau nu renunțarea la activitățile preferate, raportându-te atât la informațiile din fragmentul \nextras din volumul Sufletul nu cunoaște distanțele. Pagini de corespondență cu familia Pillat de Pia Pillat, \ncât și la experiența personală sau culturală.  \n20 de puncte \n\nÎn redactarea textului, vei avea în vedere următoarele repere: \n– formularea unei opinii față de problematica pusă în discuție, enunțarea și dezvoltarea corespunzătoare \na două argumente adecvate opiniei și formularea unei concluzii pertinente;  \n14 puncte \n– utilizarea corectă a conectorilor în argumentare, respectarea normelor limbii literare (norme de exprimare, de \nortografie și de punctuație), așezarea în pagină, lizibilitatea, respectarea precizării privind numărul minim de cuvinte. \n \n6 puncte \n \nÎn vederea acordării punctajului, textul trebuie să dezvolte subiectul propus.",
  "barem_text": "‒ formularea unei opinii față de problematica pusă în discuție (de exemplu: Consider că pregătirea \npentru un examen nu impune renunțarea la activitățile preferate. etc.) \n1 punct  \n– câte 2 puncte pentru enunțarea oricăror două argumente adecvate opiniei formulate: enunțare clară, \nîn concordanță cu opinia formulată – 2 p.; încercare de enunțare – 1 p. \n 2 x 2 puncte = 4 puncte \n‒ câte 2 puncte pentru dezvoltarea corespunzătoare a fiecăruia dintre cele două argumente enunțate: \ndezvoltare clară, nuanțată – 2 p.; încercare de dezvoltare, schematism – 1 p.  2 x 2 puncte = 4 puncte \n‒ valorificarea textului în dezvoltarea oricărui argument – 3 p./simpla citare a unor secvențe din text – 1 p.; raportarea \nla experiența personală sau culturală în dezvoltarea oricărui argument – 1 p.  \n3 puncte + 1 punct = 4 puncte \n‒ formularea unei concluzii pertinente  \n 1 punct \n‒ utilizarea corectă a conectorilor în argumentare: utilizare adecvată – 2 p.; utilizare parțial adecvată – 1 p.  2 puncte \n‒ respectarea normelor limbii literare (0-1 greșeli lexicale sau morfo-sintactice – 1 p.; 2 sau mai multe greșeli – 0 p.)  \n\n1 punct \n– respectarea normelor de ortografie și de punctuație (0-1 greșeli ortografice și de punctuație – 1 p.; 2 sau mai multe \ngreșeli – 0 p.)   \n1 punct \n‒ așezarea în pagină, lizibilitatea  \n1 punct \n‒ respectarea precizării privind numărul minim de cuvinte  \n1 punct \nÎn vederea acordării punctajului, textul trebuie să dezvolte subiectul propus.",
  "puncte": 20.0,
  "topic_curricular": "Redactare - Text argumentativ"
}
```

## 5. Validation

1. **Baseline classifier (`src/baseline.py`):** TF-IDF (`strip_accents="unicode"`, 1-2 n-grams, `sublinear_tf=True`) + balanced `LinearSVC` predicting `materie` from `cerinta_text`, with an out-of-domain vocabulary check.
   - `data/robac_full.jsonl` (5,548 items, 26 subjects): **100.0% (+/- 0.1%)** 5-fold stratified CV accuracy.
2. **Next steps:** year-based train/val/test split, LaTeX reconstruction for multi-line matrices/integrals, and LLM grading evaluation against `barem_text`.
