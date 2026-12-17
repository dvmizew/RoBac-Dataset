"""PDF extraction, noise cleaning, and rubric alignment parser for RoBac-Eval.

Supports all 16 Romanian Baccalaureate disciplines organized under
data/raw/<Discipline>/<Profile>/, with RapidOCR fallback for scanned
historical PDFs and strict Pydantic v2 validation.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import re
from pathlib import Path

import pymupdf

from src.models import BacItem, Discipline, save_jsonl

REPO_ROOT = Path(__file__).resolve().parent.parent
logger = logging.getLogger("RoBac.Parser")

CANONICAL_DISCIPLINES = {d.value for d in Discipline}

DIACRITIC_TRANSLATION = str.maketrans(
    {
        "ş": "ș",
        "Ş": "Ș",
        "ţ": "ț",
        "Ţ": "Ț",
        "Ń": "ț",
        "ń": "ț",
        "ã": "ă",
        "Ã": "Ă",
        "\uf0b7": "•",
    }
)

INSTITUTIONAL_NOISE_PATTERNS = [
    r"(?m)^\s*Ministerul\s+Educa[țt]iei.*$",
    r"(?m)^\s*Centrul\s+Na[țt]ional\s+de\s+Politici\s+[șs]i\s+Evaluare\s+[îi]n\s+Educa[țt]ie.*$",
    r"(?m)^\s*Centrul\s+Na[țt]ional\s+de\s+Evaluare\s+[șs]i\s+Examinare.*$",
    r"(?m)^\s*Centrul\s+Na[țt]ional\s+pentru\s+Curriculum\s+[șs]i\s+Evaluare.*$",
    r"(?m)^\s*Examenul\s+(?:na[țt]ional\s+)?de\s+bacalaureat.*$",
    r"(?m)^\s*Prob[ăa]\s+scris[ăa]\s+.*$",
    r"(?m)^\s*Varianta\s+\d+.*$",
    r"(?m)^\s*Barem\s+de\s+evaluare.*$",
    r"(?m)^\s*Filier[ăa]\s+.*$",
    r"(?m)^\s*Pagina\s+\d+\s+din\s+\d+.*$",
    r"(?m)^\s*Proba\s+E\.\s*[a-d]\).*$",
    r"(?m)^\s*•?\s*Toate\s+subiectele.*$",
    r"(?m)^\s*•?\s*Pentru\s+orice\s+solu.*$",
    r"(?m)^\s*•?\s*Nu\s+se\s+acord.*$",
    r"(?m)^\s*•?\s*Timpul\s+(?:efectiv\s+)?de\s+lucru.*$",
    r"(?m)^\s*•?\s*Se\s+acord[ăa]\s+(?:zece|10)\s+puncte.*$",
    r"(?m)^\s*•\s*Identificatorii\s+utilizați.*$",
    r"(?m)^\s*•\s*În\s+grafurile\s+din\s+cerințe.*$",
]

CURRICULAR_TOPICS_MATE = {
    "1": "Algebră - Numere complexe și logaritmi",
    "2": "Algebră - Funcții și ecuații",
    "3": "Algebră - Ecuații exponențiale și iraționale",
    "4": "Combinatorică - Submulțimi și probabilități",
    "5": "Geometrie analitică - Vectori și drepte în plan",
    "6": "Trigonometrie - Relații în triunghi",
}

VALID_PROFILES = {
    "mate-info",
    "stiinte-ale-naturii",
    "tehnologic",
    "pedagogic",
    "real",
    "umanist",
    "vocational",
    "teoretic",
    "organica",
    "anorganica",
    "anatomie",
    "vegetala-si-animala",
    "general",
    "istoric",
}

SECTION_PATTERNS: list[tuple[str, str, str]] = [
    (
        "Subiectul I",
        "s1",
        r"SUBIECTUL\s+I\b.*?\n(.*?)(?=SUBIECTUL\s+(?:al\s+)?II|\Z)",
    ),
    (
        "Subiectul II",
        "s2",
        r"SUBIECTUL\s+(?:al\s+)?II(?:-lea)?\b.*?\n(.*?)(?=SUBIECTUL\s+(?:al\s+)?III|\Z)",
    ),
    (
        "Subiectul III",
        "s3",
        r"SUBIECTUL\s+(?:al\s+)?III(?:-lea)?\b.*?\n(.*?)\Z",
    ),
]

_OCR_ENGINE: object | None = None


def _get_ocr_engine() -> object | None:
    """Lazy-load RapidOCR engine for scanned historical PDFs."""
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        try:
            from rapidocr_onnxruntime import RapidOCR

            _OCR_ENGINE = RapidOCR()
        except ImportError:
            logger.warning("rapidocr-onnxruntime not installed; skipping OCR fallback.")
            return None
    return _OCR_ENGINE


def clean_institutional_noise(text: str) -> str:
    """Normalize legacy Romanian diacritics and strip institutional boilerplate."""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    cleaned = cleaned.translate(DIACRITIC_TRANSLATION)
    cleaned = cleaned.replace("ﬁ", "fi").replace("ﬂ", "fl")
    for pat in INSTITUTIONAL_NOISE_PATTERNS:
        cleaned = re.sub(pat, "", cleaned, flags=re.IGNORECASE)
    return re.sub(r"\n\s*\n\s*\n+", "\n\n", cleaned).strip()


def extract_pdf_text(pdf_path: Path) -> str:
    """Extract raw text from PDF using PyMuPDF, with RapidOCR fallback for scans."""
    with pymupdf.open(pdf_path) as doc:
        text = "\n".join(str(doc[i].get_text("text")) for i in range(len(doc)))

        if len(text.strip()) < 40 and len(doc) <= 5:
            ocr = _get_ocr_engine()
            if ocr is not None:
                ocr_pages: list[str] = []
                for i in range(len(doc)):
                    pix = doc[i].get_pixmap(dpi=200)
                    res, _ = ocr(pix.tobytes("png"))  # type: ignore[operator]
                    if res:
                        ocr_pages.append("\n".join(str(line[1]) for line in res))
                if ocr_pages:
                    text = "\n".join(ocr_pages)

    return clean_institutional_noise(text)


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _clean_rubric(barem: str | None, cerinta: str) -> str | None:
    """Return stripped rubric text, or None if missing, too short, or near-identical to prompt."""
    if not barem:
        return None
    b = barem.strip()
    c = cerinta.strip()
    if len(b) < 3 or b == c:
        return None
    # Reject near-identical copies (e.g. prompt repeated with trailing '5p')
    b_toks = set(re.findall(r"\w+", b.lower()))
    c_toks = set(re.findall(r"\w+", c.lower()))
    if b_toks and c_toks:
        jacc = len(b_toks & c_toks) / len(b_toks | c_toks)
        if jacc >= 0.85:
            return None
    return b


def _slice_numbered_items(
    text: str, pattern: str, max_num: int = 10
) -> list[tuple[str, str]]:
    """Split a section into (number, body) tuples for valid exercise numbers."""
    matches = [
        m
        for m in re.compile(pattern).finditer(text)
        if m.group(1).isdigit() and 1 <= int(m.group(1)) <= max_num
    ]
    out: list[tuple[str, str]] = []
    for i, m in enumerate(matches):
        num = m.group(1)
        st = m.end()
        en = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[st:en].strip()
        if len(body) >= 10:
            out.append((num, body))
    return out


def infer_metadata(var_path: Path) -> dict[str, str | int]:
    """Infer exam metadata (year, session, discipline, profile) from path and filename."""
    name_low = var_path.name.lower()
    path_low = str(var_path).lower()

    year = 2024
    if var_path.parent.name.isdigit():
        year = int(var_path.parent.name)
    else:
        ym = re.search(r"(?<!\d)(18\d\d|19\d\d|20\d\d)(?!\d)", name_low)
        if ym:
            year = int(ym.group(1))
        else:
            logger.warning("Could not infer year for %s; defaulting to 2024.", var_path.name)

    # Prefer canonical discipline folder when structured as data/raw/<Materie>/<Profil>/file.pdf
    grandparent_name = var_path.parent.parent.name
    if grandparent_name in CANONICAL_DISCIPLINES:
        materie = grandparent_name
    elif "informatica" in name_low:
        materie = "Informatica"
    elif "matematica" in name_low or "mate_" in name_low:
        materie = "Matematica"
    elif "istorie" in name_low:
        materie = "Istorie"
    elif "fizica" in name_low:
        materie = "Fizica"
    elif "chimie" in name_low:
        materie = "Chimie"
    elif "anat_fiz" in name_low or "bio_veg" in name_low or "biologie" in name_low:
        materie = "Biologie"
    elif "geografie" in name_low:
        materie = "Geografie"
    elif "logica" in name_low:
        materie = "Logica"
    elif "psihologie" in name_low:
        materie = "Psihologie"
    elif "economie" in name_low:
        materie = "Economie"
    elif "sociologie" in name_low:
        materie = "Sociologie"
    elif "filosofie" in name_low or "filozofie" in name_low:
        materie = "Filosofie"
    elif "engleza" in name_low:
        materie = "Limba engleza"
    elif "franceza" in name_low:
        materie = "Limba franceza"
    elif "germana" in name_low:
        materie = "Limba germana"
    elif "romana" in name_low or "llr" in name_low or "e_a_" in name_low:
        materie = "Limba si literatura romana"
    else:
        materie = "General"

    parent_prof = var_path.parent.name.lower()
    if parent_prof in VALID_PROFILES:
        profil = parent_prof
    elif "mate-info" in name_low or "sp_mi" in name_low:
        profil = "mate-info"
    elif "tehn" in name_low:
        profil = "tehnologic"
    elif "stiinte" in name_low or "st-nat" in name_low or "_sn_" in name_low:
        profil = "stiinte-ale-naturii"
    elif "pedagogic" in name_low:
        profil = "pedagogic"
    elif "uman" in name_low:
        profil = "umanist"
    elif "vocational" in name_low:
        profil = "vocational"
    else:
        profil = "real"

    if materie == "Istorie" and profil == "real":
        profil = "umanist"
    elif (
        materie in {"Economie", "Sociologie", "Filosofie", "Psihologie", "Geografie", "Logica"}
        and profil == "real"
    ):
        profil = "general"

    if "simulare" in path_low:
        sesiune = "simulare"
    elif "special" in path_low:
        sesiune = "sesiunea-speciala"
    elif "antrenament" in path_low:
        sesiune = "antrenament"
    elif "toamna" in path_low or "august" in path_low:
        sesiune = "august-septembrie"
    elif "model" in path_low or (
        "var_01" in name_low and year >= 2025 and "iunie" not in name_low
    ):
        sesiune = "modele"
    else:
        sesiune = "iunie-iulie"

    sub_ses = re.match(
        r"(?:18|19|20)\d\d_([a-z0-9_]+?)_(?:biologie|chimie|economie|filosofie|fizica|geografie|informatica|istorie|limbi|logica|matematica|psihologie|romana|sociologie)",
        name_low,
    )
    if sub_ses:
        raw_ses = sub_ses.group(1).replace("_", "-")
        if raw_ses not in {
            "iunie-iulie",
            "august-septembrie",
            "simulare",
            "model",
            "speciala",
            "sesiunea-speciala",
        }:
            sesiune = raw_ses

    return {"an": year, "sesiune": sesiune, "materie": materie, "profil": profil}


def discover_exam_pairs(
    raw_dir: Path, include_historical: bool = False
) -> list[tuple[Path, Path | None]]:
    """Recursively scan raw_dir for matching statement and rubric PDF pairs."""
    pairs: list[tuple[Path, Path | None]] = []
    statement_candidates = sorted(raw_dir.rglob("*_var_*.pdf"))

    for var_f in statement_candidates:
        is_hist = var_f.parent.name.lower() == "istoric"
        if is_hist and not include_historical:
            continue

        parent = var_f.parent
        all_pdfs = {f.name.lower(): f for f in parent.glob("*.pdf")}
        name_low = var_f.name.lower()

        base_bar = re.sub(r"_(?:c|pascal)_var_", "_bar_", name_low)
        patterns = [
            name_low.replace("_var_", "_bar_"),
            base_bar,
            re.sub(r"_lro\.pdf$", ".pdf", name_low.replace("_var_", "_bar_")),
            re.sub(r"_lro\.pdf$", ".pdf", base_bar),
        ]
        match: Path | None = None
        for pat in patterns:
            if pat in all_pdfs:
                match = all_pdfs[pat]
                break

        if match:
            pairs.append((var_f, match))
        elif is_hist:
            pairs.append((var_f, None))
        else:
            logger.warning("No rubric pair found for %s", var_f.relative_to(raw_dir))

    return pairs


def _extract_subiectul_i(text: str) -> str | None:
    m = re.search(
        r"SUBIECTUL\s+I\b.*?\n(?:\(.*?\))?(.*?)(?=SUBIECTUL\s+(?:al\s+)?II|\Z)",
        text,
        re.DOTALL | re.IGNORECASE,
    )
    return m.group(1) if m else None


def parse_matematica(
    var_text: str, bar_text: str | None, meta: dict[str, str | int]
) -> list[BacItem]:
    """Parse Mathematics Subiectul I exercises and official rubric steps."""
    items: list[BacItem] = []
    an, sesiune, materie, profil = (
        int(meta["an"]),
        str(meta["sesiune"]),
        str(meta["materie"]),
        str(meta["profil"]),
    )
    ses_slug = _slugify(sesiune)

    s1_var = _extract_subiectul_i(var_text)
    if not s1_var:
        return items
    s1_bar = _extract_subiectul_i(bar_text) if bar_text else None
    bar_items = dict(_slice_numbered_items(s1_bar, r"(?:^|\n)\s*(\d+)\.\s+", max_num=6)) if s1_bar else {}

    for num, cerinta in _slice_numbered_items(
        s1_var, r"(?:^|\n)\s*(?:5p\s+)?(\d+)\.\s+", max_num=6
    ):
        item_id = f"bac_{an}_{ses_slug}_matematica_{profil}_s1_ex{num}".lower()
        items.append(
            BacItem(
                id=item_id,
                an=an,
                sesiune=sesiune,
                materie=materie,
                profil=profil,
                sectiune="Subiectul I",
                numar_cerinta=num,
                context_suport=None,
                cerinta_text=cerinta,
                barem_text=_clean_rubric(bar_items.get(num), cerinta),
                puncte=5.0,
                topic_curricular=CURRICULAR_TOPICS_MATE.get(num, "Algebră / Geometrie"),
            )
        )
    return items


def parse_informatica(
    var_text: str, bar_text: str | None, meta: dict[str, str | int]
) -> list[BacItem]:
    """Parse Computer Science Subiectul I multiple choice problems and rubric."""
    items: list[BacItem] = []
    an, sesiune, materie, profil = (
        int(meta["an"]),
        str(meta["sesiune"]),
        str(meta["materie"]),
        str(meta["profil"]),
    )
    ses_slug = _slugify(sesiune)

    s1_var = _extract_subiectul_i(var_text)
    if not s1_var:
        return items
    s1_bar = _extract_subiectul_i(bar_text) if bar_text else None

    bar_answers: dict[str, str] = {}
    bar_blocks: dict[str, str] = {}
    if s1_bar:
        bar_blocks = dict(_slice_numbered_items(s1_bar, r"(?:^|\n)\s*([1-5])\.\s+", max_num=5))
        for num, ans in re.findall(
            r"(?:^|\n)\s*([1-5])\.\s*([a-d])(?:\s|$|\.)", s1_bar, re.IGNORECASE
        ):
            bar_answers[num] = f"Răspuns corect: {ans.lower()} (4 puncte)"

    for num, cerinta in _slice_numbered_items(
        s1_var, r"(?:^|\n)\s*([1-5])\.\s+", max_num=5
    ):
        # Pre-2019 Informatica Subiectul I ex. 2 is a 26-point multi-part pseudocode problem
        is_multipart = (
            num == "2"
            and an < 2019
            and ("a)" in cerinta and "b)" in cerinta)
        )
        if is_multipart:
            puncte = 26.0
            raw_barem = bar_blocks.get(num)
        else:
            puncte = 4.0
            raw_barem = bar_answers.get(num) or bar_blocks.get(num)

        item_id = f"bac_{an}_{ses_slug}_informatica_{profil}_s1_ex{num}".lower()
        items.append(
            BacItem(
                id=item_id,
                an=an,
                sesiune=sesiune,
                materie=materie,
                profil=profil,
                sectiune="Subiectul I",
                numar_cerinta=num,
                context_suport=None,
                cerinta_text=cerinta,
                barem_text=_clean_rubric(raw_barem, cerinta),
                puncte=puncte,
                topic_curricular="Elemente de bază ale limbajului C/C++ și algoritmi",
            )
        )
    return items


def parse_romana(
    var_text: str, bar_text: str | None, meta: dict[str, str | int]
) -> list[BacItem]:
    """Parse Romanian Literature Subiectul I reading comprehension and essay prompts."""
    items: list[BacItem] = []
    an, sesiune, materie, profil = (
        int(meta["an"]),
        str(meta["sesiune"]),
        str(meta["materie"]),
        str(meta["profil"]),
    )
    ses_slug = _slugify(sesiune)

    ctx_m = re.search(
        r"Citește\s+(?:următorul\s+fragment|textul\s+de\s+mai\s+jos|următorul\s+text)\s*:\s*(.*?)(?=A\.\s*Scrie pe foaia|\Z)",
        var_text,
        re.DOTALL | re.IGNORECASE,
    )
    context_text = ctx_m.group(1).strip() if ctx_m else None

    a_m = re.search(
        r"A\.\s*Scrie pe foaia de examen.*?\n(.*?)B\.\s*Redactează",
        var_text,
        re.DOTALL | re.IGNORECASE,
    )
    bar_a_m = (
        re.search(
            r"A\.\s*\(30\s+de\s+puncte\)(.*?)B\.\s*\(20\s+de\s+puncte\)",
            bar_text,
            re.DOTALL | re.IGNORECASE,
        )
        if bar_text
        else None
    )
    bar_items = (
        dict(_slice_numbered_items(bar_a_m.group(1), r"(?:^|\n)\s*(\d+)\.\s+", max_num=5))
        if bar_a_m
        else {}
    )

    if a_m:
        for num, raw_cerinta in _slice_numbered_items(
            a_m.group(1), r"(?:^|\n)\s*(\d+)\.\s+", max_num=5
        ):
            cerinta = re.sub(r"\s*\d+\s+puncte\s*$", "", raw_cerinta).strip()
            if len(cerinta) < 10:
                continue
            item_id = f"bac_{an}_{ses_slug}_romana_{profil}_s1_a_ex{num}".lower()
            items.append(
                BacItem(
                    id=item_id,
                    an=an,
                    sesiune=sesiune,
                    materie=materie,
                    profil=profil,
                    sectiune="Subiectul I",
                    numar_cerinta=f"Subiectul I.A.{num}",
                    context_suport=context_text,
                    cerinta_text=cerinta,
                    barem_text=_clean_rubric(bar_items.get(num), cerinta),
                    puncte=6.0,
                    topic_curricular="Înțelegerea textului literar/memorialistic",
                )
            )

    b_m = re.search(
        r"B\.\s*(Redactează\s+un\s+text.*?)(?=SUBIECTUL\s+(?:al\s+)?II|\Z)",
        var_text,
        re.DOTALL | re.IGNORECASE,
    )
    bar_b_m = (
        re.search(
            r"B\.\s*\(20\s+de\s+puncte\)(.*?)(?=SUBIECTUL\s+(?:al\s+)?II|\Z)",
            bar_text,
            re.DOTALL | re.IGNORECASE,
        )
        if bar_text
        else None
    )
    if b_m:
        cerinta_b = b_m.group(1).strip()
        if len(cerinta_b) >= 20:
            barem_b = _clean_rubric(bar_b_m.group(1) if bar_b_m else None, cerinta_b)
            item_id = f"bac_{an}_{ses_slug}_romana_{profil}_s1_b".lower()
            items.append(
                BacItem(
                    id=item_id,
                    an=an,
                    sesiune=sesiune,
                    materie=materie,
                    profil=profil,
                    sectiune="Subiectul I",
                    numar_cerinta="Subiectul I.B",
                    context_suport=None,
                    cerinta_text=cerinta_b,
                    barem_text=barem_b,
                    puncte=20.0,
                    topic_curricular="Redactare - Text argumentativ",
                )
            )

    return items


def parse_generic_discipline(
    var_text: str, bar_text: str | None, meta: dict[str, str | int]
) -> list[BacItem]:
    """Parse standard CNPEE Baccalaureate disciplines (3-section, Physics A-D, or full paper)."""
    items: list[BacItem] = []
    an, sesiune, materie, profil = (
        int(meta["an"]),
        str(meta["sesiune"]),
        str(meta["materie"]),
        str(meta["profil"]),
    )
    ses_slug = _slugify(sesiune)
    mat_slug = _slugify(materie)

    for sec_label, sec_slug, pat in SECTION_PATTERNS:
        vm = re.search(pat, var_text, re.DOTALL | re.IGNORECASE)
        bm = re.search(pat, bar_text, re.DOTALL | re.IGNORECASE) if bar_text else None
        if not vm:
            continue
        cerinta = vm.group(1).strip()
        if len(cerinta) < 20:
            continue
        pts_m = re.search(r"\(\s*(\d+(?:\.\d+)?)\s*(?:de\s+)?puncte\s*\)", vm.group(0)[:120], re.IGNORECASE)
        sec_puncte = float(pts_m.group(1)) if pts_m and 0 < float(pts_m.group(1)) <= 100 else 30.0
        item_id = f"bac_{an}_{ses_slug}_{mat_slug}_{profil}_{sec_slug}".lower()
        items.append(
            BacItem(
                id=item_id,
                an=an,
                sesiune=sesiune,
                materie=materie,
                profil=profil,
                sectiune=sec_label,
                numar_cerinta=sec_slug.upper(),
                context_suport=None,
                cerinta_text=cerinta,
                barem_text=_clean_rubric(bm.group(1) if bm else None, cerinta),
                puncte=sec_puncte,
                topic_curricular=f"{materie} - {sec_label}",
            )
        )

    if not items:
        area_pat = re.compile(
            r"(?m)^([A-D])\.\s+([A-ZĂÂÎȘȚ][^\n]{3,})\n(.*?)(?=\n[A-D]\.\s+[A-ZĂÂÎȘȚ]|\Z)",
            re.DOTALL,
        )
        v_areas = list(area_pat.finditer(var_text))
        b_areas = (
            {m.group(1): m.group(3).strip() for m in area_pat.finditer(bar_text)}
            if bar_text
            else {}
        )
        for m in v_areas:
            letter, title, body = m.group(1), m.group(2).strip(), m.group(3).strip()
            if len(body) < 20:
                continue
            cerinta = f"{title}\n{body}"
            item_id = f"bac_{an}_{ses_slug}_{mat_slug}_{profil}_area_{letter}".lower()
            items.append(
                BacItem(
                    id=item_id,
                    an=an,
                    sesiune=sesiune,
                    materie=materie,
                    profil=profil,
                    sectiune=f"Subiectul {letter}",
                    numar_cerinta=letter,
                    context_suport=None,
                    cerinta_text=cerinta,
                    barem_text=_clean_rubric(b_areas.get(letter), cerinta),
                    puncte=15.0,
                    topic_curricular=f"{materie} - {title[:60]}",
                )
            )

    if not items and len(var_text.strip()) >= 50:
        cerinta = var_text.strip()
        item_id = f"bac_{an}_{ses_slug}_{mat_slug}_{profil}_full".lower()
        items.append(
            BacItem(
                id=item_id,
                an=an,
                sesiune=sesiune,
                materie=materie,
                profil=profil,
                sectiune="Subiectul I",
                numar_cerinta="full",
                context_suport=None,
                cerinta_text=cerinta,
                barem_text=_clean_rubric(bar_text, cerinta),
                puncte=90.0,
                topic_curricular=f"{materie} - Subiect complet",
            )
        )

    return items


def parse_exam_pair(subiect_pdf: Path, barem_pdf: Path | None) -> list[BacItem]:
    """Route a discovered PDF pair to the corresponding discipline parser."""
    meta = infer_metadata(subiect_pdf)
    var_text = extract_pdf_text(subiect_pdf)
    bar_text = extract_pdf_text(barem_pdf) if barem_pdf is not None else None

    materie = meta["materie"]
    if str(meta["profil"]) == "istoric":
        return parse_generic_discipline(var_text, bar_text, meta)
    if materie == "Matematica":
        return parse_matematica(var_text, bar_text, meta)
    if materie == "Informatica":
        return parse_informatica(var_text, bar_text, meta)
    if materie == "Limba si literatura romana":
        return parse_romana(var_text, bar_text, meta)
    if materie != "General":
        return parse_generic_discipline(var_text, bar_text, meta)

    logger.warning("Discipline '%s' parser not configured.", materie)
    return []


def _deduplicate_items(items: list[BacItem]) -> list[BacItem]:
    """Deduplicate items by ID and normalized prompt text, preferring items with rubrics."""
    by_id: dict[str, BacItem] = {}
    for it in items:
        prev = by_id.get(it.id)
        if prev is None or (prev.barem_text is None and it.barem_text is not None):
            by_id[it.id] = it

    by_content: dict[str, BacItem] = {}
    for it in by_id.values():
        norm = re.sub(r"\s+", " ", it.cerinta_text.lower()).strip()[:300]
        key = hashlib.sha256(f"{it.materie}|{norm}".encode()).hexdigest()
        prev = by_content.get(key)
        if prev is None or (prev.barem_text is None and it.barem_text is not None):
            by_content[key] = it

    return list(by_content.values())


DEFAULT_RAW_DIR = REPO_ROOT / "data/raw"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "data/robac_full.jsonl"


def run_pipeline(
    raw_dir: Path = DEFAULT_RAW_DIR,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    include_historical: bool = False,
) -> list[BacItem]:
    """Execute end-to-end discovery, parsing, validation, deduplication, and export."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw directory does not exist: {raw_dir}")

    pairs = discover_exam_pairs(raw_dir, include_historical=include_historical)
    if not pairs:
        raise FileNotFoundError(
            f"No matching PDF pairs (*_var_*.pdf and *_bar_*.pdf) found under {raw_dir}."
        )

    logger.info("Discovered %d exam pairs across %s", len(pairs), raw_dir)

    all_parsed: list[BacItem] = []
    for var_p, bar_p in pairs:
        parsed = parse_exam_pair(var_p, bar_p)
        all_parsed.extend(parsed)

    final_items = _deduplicate_items(all_parsed)
    save_jsonl(final_items, output_path)
    logger.info(
        "Exported %d deduplicated, validated BacItem records to %s (from %d raw)",
        len(final_items),
        output_path,
        len(all_parsed),
    )
    return final_items


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    parser = argparse.ArgumentParser(
        description="RoBac-Eval: PDF Extraction and Healing Parser"
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Root directory with raw exam PDFs (defaults to data/raw)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output JSONL path (defaults to data/robac_full.jsonl)",
    )
    parser.add_argument(
        "--include-historical",
        action="store_true",
        help="Include pre-2008 historical OCR archives (no official digital rubrics)",
    )
    args = parser.parse_args()

    items = run_pipeline(
        raw_dir=args.raw_dir,
        output_path=args.output,
        include_historical=args.include_historical,
    )
    print(f"\n[OK] Pipeline completed. Total records in {args.output}: {len(items)}")


if __name__ == "__main__":
    main()
