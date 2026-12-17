"""PDF extraction, noise cleaning, and rubric alignment parser for RoBac-Eval.

Supports all 26 Romanian Baccalaureate disciplines organized under
data/raw/<Discipline>/<Profile>/, with coordinate-based formula reconstruction,
RapidOCR fallback for scanned historical PDFs, and strict Pydantic v2 validation.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import re
import statistics
import sys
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
        # Windows/Adobe Symbol font Private Use Area glyphs (0xF0xx, 0xF8xx)
        "\uf028": "(",
        "\uf029": ")",
        "\uf02b": "+",
        "\uf02d": "−",
        "\uf03c": "<",
        "\uf03d": "=",
        "\uf03e": ">",
        "\uf040": "≅",
        "\uf041": "A",
        "\uf044": "Δ",
        "\uf046": "Φ",
        "\uf053": "Σ",
        "\uf057": "Ω",
        "\uf05b": "[",
        "\uf05d": "]",
        "\uf061": "α",
        "\uf062": "β",
        "\uf064": "δ",
        "\uf065": "ε",
        "\uf066": "φ",
        "\uf067": "γ",
        "\uf068": "η",
        "\uf06c": "λ",
        "\uf06d": "μ",
        "\uf06e": "ν",
        "\uf06f": "°",
        "\uf070": "π",
        "\uf071": "θ",
        "\uf072": "ρ",
        "\uf073": "σ",
        "\uf074": "τ",
        "\uf075": "",
        "\uf077": "ω",
        "\uf07b": "{",
        "\uf07d": "}",
        "\uf0a1": "ℝ",
        "\uf0a2": "′",
        "\uf0a3": "≤",
        "\uf0a5": "∞",
        "\uf0ab": "↔",
        "\uf0ac": "←",
        "\uf0ae": "→",
        "\uf0b0": "°",
        "\uf0b1": "±",
        "\uf0b3": "≥",
        "\uf0b7": "•",
        "\uf0b9": "≠",
        "\uf0bb": "≈",
        "\uf0be": "",
        "\uf0c6": "∅",
        "\uf0c7": "∩",
        "\uf0c8": "∪",
        "\uf0cc": "⊂",
        "\uf0cd": "⊆",
        "\uf0ce": "∈",
        "\uf0cf": "∉",
        "\uf0d6": "√",
        "\uf0d7": "×",
        "\uf0db": "⇔",
        "\uf0de": "⇒",
        "\uf0df": "←",
        "\uf0ef": "",
        "\uf0f2": "∫",
        "\uf8f4": "",
        # Extensible tall delimiters (top -> delimiter, middle/bottom extenders -> empty)
        "\uf0e6": "(",
        "\uf0e7": "",
        "\uf0e8": "",
        "\uf0f6": ")",
        "\uf0f7": "",
        "\uf0f8": "",
        "\uf0e9": "[",
        "\uf0ea": "",
        "\uf0eb": "",
        "\uf0f9": "]",
        "\uf0fa": "",
        "\uf0fb": "",
        "\uf0ec": "{",
        "\uf0ed": "",
        "\uf0ee": "",
        "\uf0fc": "}",
        "\uf0fd": "",
        "\uf0fe": "",
        "\uf8eb": "(",
        "\uf8ec": "",
        "\uf8ed": "",
        "\uf8f6": ")",
        "\uf8f7": "",
        "\uf8f8": "",
        "\uf8ee": "[",
        "\uf8ef": "",
        "\uf8f0": "",
        "\uf8f9": "]",
        "\uf8fa": "",
        "\uf8fb": "",
        "\uf8f1": "{",
        "\uf8f2": "",
        "\uf8f3": "",
        "\uf8fc": "}",
        "\uf8fd": "",
        "\uf8fe": "",
        "\uf8e7": "",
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
    "dnl",
    "bilingv",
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
        r"SUBIECTUL\s+(?:al\s+)?II(?:\s*[-–—48]\s*lea)?\b.*?\n(.*?)(?=SUBIECTUL\s+(?:al\s+)?III+|\Z)",
    ),
    (
        "Subiectul III",
        "s3",
        r"SUBIECTUL\s+(?:al\s+)?III+(?:\s*[-–—48]\s*lea)?\b.*?\n(.*?)\Z",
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


def clean_institutional_noise(text: str, keep_varianta: bool = False) -> str:
    """Normalize legacy Romanian diacritics and strip institutional boilerplate."""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    cleaned = cleaned.translate(DIACRITIC_TRANSLATION)
    cleaned = cleaned.replace("ﬁ", "fi").replace("ﬂ", "fl")
    for pat in INSTITUTIONAL_NOISE_PATTERNS:
        if keep_varianta and "Varianta" in pat:
            continue
        cleaned = re.sub(pat, "", cleaned, flags=re.IGNORECASE)
    return re.sub(r"\n\s*\n\s*\n+", "\n\n", cleaned).strip()


def _append_script(base: str, marker: str, part: str) -> str:
    """Append or merge a superscript (^) or subscript (_) onto the previous token."""
    escaped = re.escape(marker)
    m_braced = re.search(rf"{escaped}\{{([^{{}}]+)\}}$", base)
    if m_braced:
        merged = m_braced.group(1) + part
        return base[: m_braced.start()] + f"{marker}{{{merged}}}"
    m_single = re.search(rf"{escaped}([^\s^{{}}_])$", base)
    if m_single:
        merged = m_single.group(1) + part
        return base[: m_single.start()] + f"{marker}{{{merged}}}"
    return base + (f"{marker}{{{part}}}" if len(part) > 1 else f"{marker}{part}")


def _is_math_stack_candidate(text: str) -> bool:
    """Return True if a span looks like a short math numerator/denominator rather than prose."""
    if not text or len(text) > 18:
        return False
    # Reject normal Romanian/foreign prose words (>= 5 letters) unless math keywords
    words = re.findall(r"[a-zA-ZăâîșțĂÂÎȘȚ]{5,}", text)
    math_kw = {"sin", "cos", "lim", "log", "arcsin", "arccos", "arctg", "const", "det"}
    return not any(w.lower() not in math_kw for w in words)


def _recover_font_diacritics(doc: pymupdf.Document, page_idx: int) -> dict[tuple[str, int], str]:
    """Recover missing U+0218-U+021B (Ș/ș/Ț/ț) from broken PDF ToUnicode CMaps.

    In some 2014-2015 CNPEE Word->PDF exports, subset TrueType fonts omit
    scommaaccent/tcommaaccent from /ToUnicode, causing PyMuPDF to emit raw
    control codes (0x01-0x1f). Because ț/ș share exact advance widths with
    t/s (and Ț/Ș with T/S) within the same font, comparing unmapped codes'
    widths in /Widths against the font's own mapped s/t/S/T widths recovers
    the original Romanian diacritics deterministically.
    """
    mapping: dict[tuple[str, int], str] = {}
    for f in doc.get_page_fonts(page_idx):
        xref, base_font = int(f[0]), str(f[3])
        obj = doc.xref_object(xref)
        if "/ToUnicode" not in obj or "/Widths" not in obj or "/FirstChar" not in obj:
            continue
        fc_m = re.search(r"/FirstChar\s+(\d+)", obj)
        tu_m = re.search(r"/ToUnicode\s+(\d+)\s+0\s+R", obj)
        w_m = re.search(r"/Widths\s*\[([^\]]+)\]", obj, re.DOTALL)
        if not (fc_m and tu_m and w_m):
            continue
        first_char = int(fc_m.group(1))
        widths = [int(float(x)) for x in w_m.group(1).split()]
        cmap_bytes = doc.xref_stream(int(tu_m.group(1)))
        if not cmap_bytes:
            continue
        cmap = cmap_bytes.decode("latin1", errors="ignore")
        mapped: dict[int, str] = {}
        for a, b, u in re.findall(
            r"<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>", cmap
        ):
            start, end, u0 = int(a, 16), int(b, 16), int(u, 16)
            for code in range(start, end + 1):
                mapped[code] = chr(u0 + (code - start))
        for a, u in re.findall(r"<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>", cmap):
            if len(a) <= 2 and len(u) == 4:
                mapped.setdefault(int(a, 16), chr(int(u, 16)))

        ref_widths: dict[str, int] = {}
        for code, ch in mapped.items():
            if ch in ("t", "s", "T", "S"):
                idx = code - first_char
                if 0 <= idx < len(widths):
                    ref_widths[ch] = widths[idx]
        if not ("t" in ref_widths and "s" in ref_widths):
            continue

        short_font = base_font.split("+", 1)[-1]
        for code in range(first_char, min(first_char + len(widths), 0x20)):
            if code in mapped or code in (0x09, 0x0A, 0x0D):
                continue
            w = widths[code - first_char]
            recovered: str | None = None
            if w == ref_widths["t"]:
                recovered = "ț"
            elif w == ref_widths["s"]:
                recovered = "ș"
            elif "T" in ref_widths and w == ref_widths["T"]:
                recovered = "Ț"
            elif "S" in ref_widths and w == ref_widths["S"]:
                recovered = "Ș"
            if recovered:
                mapping[(base_font, code)] = recovered
                mapping[(short_font, code)] = recovered
    return mapping


def extract_page_layout(page: pymupdf.Page) -> str:
    """Reconstruct readable text and inline math formulas from PDF span coordinates.

    Groups spans by visual baseline (y-center) so Equation Editor / MathType
    operators, superscripts, subscripts, and simple stacked fractions stay
    inline instead of breaking across vertical newlines.
    """
    data = page.get_text("dict")
    has_ctrl = any(
        re.search(r"[\x01-\x08\x0b\x0c\x0e-\x1f]", str(span.get("text", "")))
        for block in data.get("blocks", [])
        if block.get("type") == 0
        for line in block.get("lines", [])
        for span in line.get("spans", [])
    )
    font_map = (
        _recover_font_diacritics(page.parent, page.number)
        if has_ctrl and page.parent is not None
        else {}
    )
    spans: list[dict[str, float | str | bool]] = []
    for block in data.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                raw = str(span.get("text", ""))
                if font_map and re.search(r"[\x01-\x08\x0b\x0c\x0e-\x1f]", raw):
                    sp_font = str(span.get("font", ""))
                    short_sp_font = sp_font.split("+", 1)[-1]
                    raw = "".join(
                        font_map.get((sp_font, ord(ch)))
                        or font_map.get((short_sp_font, ord(ch)))
                        or ch
                        for ch in raw
                    )
                raw = raw.translate(DIACRITIC_TRANSLATION)
                if not raw.strip():
                    continue
                x0, y0, x1, y1 = span["bbox"]
                spans.append(
                    {
                        "text": raw.strip(),
                        "lead_sp": raw[0].isspace(),
                        "trail_sp": raw[-1].isspace(),
                        "x0": float(x0),
                        "y0": float(y0),
                        "x1": float(x1),
                        "y1": float(y1),
                        "yc": (float(y0) + float(y1)) / 2.0,
                        "size": float(span.get("size", 11.0)),
                    }
                )
    if not spans:
        return ""

    spans.sort(key=lambda s: (float(s["yc"]), float(s["x0"])))

    rows: list[list[dict[str, float | str | bool]]] = []
    row_ycs: list[float] = []
    for sp in spans:
        best_idx = -1
        best_dist = 999.0
        sp_yc = float(sp["yc"])
        sp_size = float(sp["size"])
        tol = max(4.5, min(sp_size, 12.0) * 0.55)
        for idx in range(max(0, len(rows) - 5), len(rows)):
            dist = abs(sp_yc - row_ycs[idx])
            if dist <= tol and dist < best_dist:
                best_dist = dist
                best_idx = idx
        if best_idx >= 0:
            rows[best_idx].append(sp)
            main_ycs = [float(s["yc"]) for s in rows[best_idx] if float(s["size"]) >= 9.0]
            row_ycs[best_idx] = statistics.median(
                main_ycs or [float(s["yc"]) for s in rows[best_idx]]
            )
        else:
            rows.append([sp])
            row_ycs.append(sp_yc)

    # Merge tiny isolated math rows (e.g. fraction numerators/denominators, limits)
    # into their closest adjacent row if horizontally overlapping.
    changed = True
    while changed and len(rows) > 1:
        changed = False
        i = 0
        while i < len(rows):
            r = rows[i]
            r_text = "".join(str(s["text"]) for s in r)
            if (
                len(r) <= 3
                and len(r_text) <= 10
                and not re.match(r"^(?:[1-9]\.|[a-d]\)|SUBIECTUL|I+|5p|10p|30p)", r_text)
            ):
                rx0 = min(float(s["x0"]) for s in r)
                rx1 = max(float(s["x1"]) for s in r)
                best_target = -1
                best_gap = 13.0
                for cand in (i - 1, i + 1):
                    if 0 <= cand < len(rows):
                        gap = abs(row_ycs[i] - row_ycs[cand])
                        if gap <= best_gap:
                            cx0 = min(float(s["x0"]) for s in rows[cand])
                            cx1 = max(float(s["x1"]) for s in rows[cand])
                            if rx0 <= cx1 + 4.0 and rx1 >= cx0 - 4.0:
                                best_gap = gap
                                best_target = cand
                if best_target >= 0:
                    rows[best_target].extend(r)
                    rows.pop(i)
                    row_ycs.pop(i)
                    changed = True
                    continue
            i += 1

    out_lines: list[str] = []
    for r in rows:
        r.sort(key=lambda s: (float(s["x0"]), float(s["yc"])))
        sizes = [float(s["size"]) for s in r]
        base_size = statistics.median(sizes) if sizes else 11.0
        main_ycs = [float(s["yc"]) for s in r if float(s["size"]) >= base_size * 0.85]
        base_yc = statistics.median(main_ycs or [float(s["yc"]) for s in r])

        # Each token: (x0, x1, text, lead_sp, trail_sp)
        tokens: list[tuple[float, float, str, bool, bool]] = []
        used = [False] * len(r)
        for idx, sp in enumerate(r):
            if used[idx]:
                continue
            sp_x0, sp_x1 = float(sp["x0"]), float(sp["x1"])
            sp_yc, sp_size = float(sp["yc"]), float(sp["size"])
            sp_txt = str(sp["text"])

            group = [idx]
            gx0, gx1 = sp_x0, sp_x1
            if _is_math_stack_candidate(sp_txt):
                for j in range(idx + 1, len(r)):
                    if used[j]:
                        continue
                    sp2 = r[j]
                    sp2_x0, sp2_x1 = float(sp2["x0"]), float(sp2["x1"])
                    if sp2_x0 > gx1 + 1.5:
                        break
                    if not _is_math_stack_candidate(str(sp2["text"])):
                        continue
                    overlap = min(gx1, sp2_x1) - max(gx0, sp2_x0)
                    min_w = max(1.0, min(gx1 - gx0, sp2_x1 - sp2_x0))
                    if overlap / min_w >= 0.35 and abs(float(sp2["yc"]) - sp_yc) >= 4.0:
                        group.append(j)
                        gx0 = min(gx0, sp2_x0)
                        gx1 = max(gx1, sp2_x1)
            for g in group:
                used[g] = True

            if len(group) == 2:
                a, b = sorted((r[group[0]], r[group[1]]), key=lambda s: float(s["yc"]))
                top_t, bot_t = str(a["text"]), str(b["text"])
                prev_tok = tokens[-1][2] if tokens else ""
                if (
                    float(a["size"]) <= base_size * 0.85
                    and float(b["size"]) <= base_size * 0.85
                    and re.search(r"[CA∫∑∏]$", prev_tok)
                ):
                    t_str = (
                        f"_{{{bot_t}}}^{{{top_t}}}"
                        if len(bot_t) > 1 or len(top_t) > 1
                        else f"_{bot_t}^{top_t}"
                    )
                    tokens[-1] = (
                        tokens[-1][0],
                        max(tokens[-1][1], gx1),
                        tokens[-1][2] + t_str,
                        tokens[-1][3],
                        bool(a["trail_sp"] or b["trail_sp"]),
                    )
                else:
                    t_str = (
                        f"({top_t})/({bot_t})"
                        if (" " in top_t or " " in bot_t)
                        else f"{top_t}/{bot_t}"
                    )
                    tokens.append(
                        (
                            gx0,
                            gx1,
                            t_str,
                            bool(a["lead_sp"] or b["lead_sp"]),
                            bool(a["trail_sp"] or b["trail_sp"]),
                        )
                    )
            elif len(group) > 2:
                sub_spans = sorted(
                    (r[g] for g in group), key=lambda s: (float(s["yc"]), float(s["x0"]))
                )
                top_parts = [str(s["text"]) for s in sub_spans if float(s["yc"]) < base_yc]
                bot_parts = [str(s["text"]) for s in sub_spans if float(s["yc"]) >= base_yc]
                if top_parts and bot_parts:
                    t_str = f"{''.join(top_parts)}/{''.join(bot_parts)}"
                else:
                    t_str = " ".join(str(s["text"]) for s in sub_spans)
                tokens.append((gx0, gx1, t_str, False, False))
            else:
                dy = sp_yc - base_yc
                is_small = sp_size <= base_size * 0.84
                if (
                    is_small
                    and dy <= -2.2
                    and tokens
                    and sp_txt not in {".", ",", ";", ":", "′", "°"}
                    and (sp_x0 - tokens[-1][1]) <= 6.0
                ):
                    new_tok = _append_script(tokens[-1][2], "^", sp_txt)
                    tokens[-1] = (
                        tokens[-1][0],
                        max(tokens[-1][1], sp_x1),
                        new_tok,
                        tokens[-1][3],
                        bool(sp["trail_sp"]),
                    )
                elif (
                    is_small
                    and dy >= 2.2
                    and tokens
                    and sp_txt not in {".", ",", ";", ":"}
                    and (sp_x0 - tokens[-1][1]) <= 6.0
                ):
                    new_tok = _append_script(tokens[-1][2], "_", sp_txt)
                    tokens[-1] = (
                        tokens[-1][0],
                        max(tokens[-1][1], sp_x1),
                        new_tok,
                        tokens[-1][3],
                        bool(sp["trail_sp"]),
                    )
                else:
                    tokens.append(
                        (sp_x0, sp_x1, sp_txt, bool(sp["lead_sp"]), bool(sp["trail_sp"]))
                    )

        parts: list[str] = []
        for idx, (x0, _x1, txt, lead_sp, _trail_sp) in enumerate(tokens):
            if idx == 0:
                parts.append(txt)
                continue
            prev_x1 = tokens[idx - 1][1]
            prev_trail = tokens[idx - 1][4]
            prev_txt = parts[-1]
            gap = x0 - prev_x1
            if txt in {".", ",", ";", ":", ")", "]", "}", "?", "!"}:
                parts.append(txt)
            elif prev_txt.endswith(("(", "[", "{", "^", "_")) and not prev_trail:
                parts.append(txt)
            elif prev_trail or lead_sp or gap > 1.2:
                parts.append(" " + txt)
            else:
                parts.append(txt)
        line_str = re.sub(r"[ \t]{2,}", " ", "".join(parts)).strip()
        if line_str:
            out_lines.append(line_str)
    return "\n".join(out_lines)


def extract_pdf_text(pdf_path: Path, keep_varianta: bool = False) -> str:
    """Extract raw text from PDF using layout-aware PyMuPDF, with RapidOCR fallback for scans."""
    try:
        with pymupdf.open(pdf_path) as doc:
            text = "\n".join(extract_page_layout(doc[i]) for i in range(len(doc)))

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
    except (pymupdf.FileDataError, RuntimeError, OSError) as exc:
        logger.warning("Skipping unreadable PDF %s: %s", pdf_path, exc)
        return ""

    return clean_institutional_noise(text, keep_varianta=keep_varianta)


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
    elif "maghiara" in name_low:
        materie = "Limba si literatura maghiara"
    elif "germana_materna" in name_low:
        materie = "Limba si literatura germana materna"
    elif "sarba" in name_low:
        materie = "Limba si literatura sarba"
    elif "slovaca" in name_low:
        materie = "Limba si literatura slovaca"
    elif "croata" in name_low:
        materie = "Limba si literatura croata"
    elif "turca" in name_low:
        materie = "Limba si literatura turca"
    elif "ucraineana" in name_low:
        materie = "Limba si literatura ucraineana"
    elif "italiana_materna" in name_low:
        materie = "Limba si literatura italiana materna"
    elif "cultura_spaniola" in name_low:
        materie = "Cultura spaniola"
    elif "francofon" in path_low or "dnl" in path_low:
        materie = "Bacalaureat francofon DNL"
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
        var_to_bar = name_low.replace("_var_", "_bar_")
        sp_bar = re.sub(r"_(?:c|pascal)(?=_sp_)", "", var_to_bar)
        patterns = [
            var_to_bar,
            base_bar,
            sp_bar,
            re.sub(r"_l[a-z]{2}\.pdf$", "_lro.pdf", var_to_bar),
            re.sub(r"_lro\.pdf$", ".pdf", var_to_bar),
            re.sub(r"_lro\.pdf$", ".pdf", base_bar),
            re.sub(r"_lro\.pdf$", ".pdf", sp_bar),
        ]
        match: Path | None = None
        for pat in patterns:
            if pat != name_low and pat in all_pdfs:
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
    bar_items = (
        dict(_slice_numbered_items(s1_bar, r"(?:^|\n)\s*(\d+)[.)]\s+", max_num=6))
        if s1_bar
        else {}
    )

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
        if an >= 2019:
            # Modern CNPEE format: "1a  2d  3c  4d  5b" or "1. a  2. d ..."
            for num, ans in re.findall(r"\b([1-5])\.?\s*([a-d])\b", s1_bar, re.IGNORECASE):
                bar_answers.setdefault(num, f"Răspuns corect: {ans.lower()} (4 puncte)")
        else:
            # Pre-2019: only ex. 1 is multiple-choice (4p); ex. 2 is 26p pseudocode
            m1 = re.search(r"(?:^|\n)\s*1\.?\s*([a-d])\b", s1_bar, re.IGNORECASE)
            if m1:
                bar_answers["1"] = f"Răspuns corect: {m1.group(1).lower()} (4 puncte)"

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
        r"Citește(?:,\s*cu\s+atenție,)?\s+(?:următorul\s+fragment|textul\s+de\s+mai\s+jos|următorul\s+text)\s*[:.]\s*(.*?)(?=A\.\s*Scrie pe foaia|\Z)",
        var_text,
        re.DOTALL | re.IGNORECASE,
    )
    if not ctx_m:
        ctx_m = re.search(
            r"SUBIECTUL\s+I\s*\(\s*50\s+de\s+puncte\s*\)\s*(.*?)(?=A\.\s*Scrie pe foaia|\Z)",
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

    if not items:
        return parse_generic_discipline(var_text, bar_text, meta)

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

    if materie != "Fizica":
        for sec_label, sec_slug, pat in SECTION_PATTERNS:
            vm = re.search(pat, var_text, re.DOTALL | re.IGNORECASE)
            bm = re.search(pat, bar_text, re.DOTALL | re.IGNORECASE) if bar_text else None
            if not vm:
                continue
            cerinta = vm.group(1).strip()
            if len(cerinta) < 20:
                continue
            pts_m = re.search(
                r"\(\s*(\d+(?:\.\d+)?)\s*(?:de\s+)?puncte\s*\)",
                vm.group(0)[:120],
                re.IGNORECASE,
            )
            sec_puncte = (
                float(pts_m.group(1))
                if pts_m and 0 < float(pts_m.group(1)) <= 100
                else 30.0
            )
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
        # Physics A/B/C/D thematic areas (45p per area: I=15p, II=15p, III=15p)
        area_hdr = (
            r"[A-D]\.\s+(?:MECANIC[ĂA]|ELEMENTE\s+DE\s+TERMODINAMIC[ĂA]|PRODUCEREA[^\n]{5,}|OPTIC[ĂA])[^\n]*"
        )
        area_pat = re.compile(
            rf"(?mi)^([A-D])\.\s+(MECANIC[ĂA]|ELEMENTE\s+DE\s+TERMODINAMIC[ĂA]|PRODUCEREA\s+[ȘS]I\s+UTILIZAREA\s+CURENTULUI\s+CONTINUU|OPTIC[ĂA])[^\n]*\n(.*?)(?=\n{area_hdr}\n|\Z)",
            re.DOTALL,
        )
        v_best: dict[str, tuple[str, str]] = {}
        for m in area_pat.finditer(var_text):
            letter, title, body = m.group(1).upper(), m.group(2).strip(), m.group(3).strip()
            if len(body) >= 100 and (
                letter not in v_best or len(body) > len(v_best[letter][1])
            ):
                v_best[letter] = (title, body)

        b_best: dict[str, str] = {}
        if bar_text:
            for m in area_pat.finditer(bar_text):
                letter, body = m.group(1).upper(), m.group(3).strip()
                if len(body) >= 20 and (
                    letter not in b_best or len(body) > len(b_best[letter])
                ):
                    b_best[letter] = body

        for letter, (title, body) in sorted(v_best.items()):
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
                    barem_text=_clean_rubric(b_best.get(letter), cerinta),
                    puncte=45.0,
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


def _clean_historical_text(text: str) -> str:
    """Normalize LaTeX decomposed Romanian diacritics and RapidOCR CJK/fullwidth artifacts."""
    replacements = [
        ("˘a", "ă"),
        ("˘A", "Ă"),
        ("ˆa", "â"),
        ("ˆA", "Â"),
        ("ˆı", "î"),
        ("ˆI", "Î"),
        ("ˆi", "î"),
        ("s¸", "ș"),
        ("¸s", "ș"),
        ("s,", "ș"),
        ("S¸", "Ș"),
        ("¸S", "Ș"),
        ("S,", "Ș"),
        ("t¸", "ț"),
        ("¸t", "ț"),
        ("t,", "ț"),
        ("T¸", "Ț"),
        ("¸T", "Ț"),
        ("T,", "Ț"),
        ("（", "("),
        ("）", ")"),
        ("：", ":"),
        ("，", ","),
        ("；", ";"),
        ("入", "λ"),
    ]
    out = text
    for old, new in replacements:
        out = out.replace(old, new)
    return out


def parse_historical_matematica(
    var_text: str, meta: dict[str, str | int]
) -> list[BacItem]:
    """Parse historical 1895-2007 Mathematics PDFs (scans + multi-variant LaTeX archives)."""
    items: list[BacItem] = []
    an, sesiune, materie, profil = (
        int(meta["an"]),
        str(meta["sesiune"]),
        str(meta["materie"]),
        str(meta["profil"]),
    )
    ses_slug = _slugify(sesiune)
    cleaned = _clean_historical_text(var_text)

    # 1. 1998-2002 multi-variant PDFs separated by "Varianta N"
    var_matches = list(re.finditer(r"(?m)^Varianta\s+(\d+)\b", cleaned, re.IGNORECASE))
    if len(var_matches) >= 2:
        for idx, m in enumerate(var_matches):
            vnum = m.group(1)
            st = m.end()
            en = var_matches[idx + 1].start() if idx + 1 < len(var_matches) else len(cleaned)
            body = cleaned[st:en].strip()
            if len(body) < 50:
                continue
            item_id = f"bac_{an}_{ses_slug}_matematica_{profil}_v{vnum}_{idx + 1}".lower()
            items.append(
                BacItem(
                    id=item_id,
                    an=an,
                    sesiune=sesiune,
                    materie=materie,
                    profil=profil,
                    sectiune="Subiectul I",
                    numar_cerinta=f"Varianta {vnum}",
                    context_suport=None,
                    cerinta_text=body,
                    barem_text=None,
                    puncte=90.0,
                    topic_curricular=f"Matematică istorică ({an}) - Varianta {vnum}",
                )
            )
        return items

    # 2. 2003-2007 multi-track PDFs separated by "M1", "M2", "M1-1", etc.
    m_matches = list(re.finditer(r"(?m)^(M[1-4](?:-\d+)?)\s*$", cleaned))
    if len(m_matches) >= 2:
        for idx, m in enumerate(m_matches):
            track = m.group(1)
            st = m.end()
            en = m_matches[idx + 1].start() if idx + 1 < len(m_matches) else len(cleaned)
            body = cleaned[st:en].strip()
            if len(body) < 50:
                continue
            t_slug = _slugify(track)
            item_id = f"bac_{an}_{ses_slug}_matematica_{profil}_{t_slug}_{idx + 1}".lower()
            items.append(
                BacItem(
                    id=item_id,
                    an=an,
                    sesiune=sesiune,
                    materie=materie,
                    profil=profil,
                    sectiune="Subiectul I",
                    numar_cerinta=track,
                    context_suport=None,
                    cerinta_text=body,
                    barem_text=None,
                    puncte=90.0,
                    topic_curricular=f"Matematică istorică ({an}) - {track}",
                )
            )
        return items

    # 3. 1895-1997 single-page OCR scans
    if len(cleaned.strip()) >= 50:
        item_id = f"bac_{an}_{ses_slug}_matematica_{profil}_full".lower()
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
                cerinta_text=cleaned.strip(),
                barem_text=None,
                puncte=90.0,
                topic_curricular=f"Matematică istorică ({an})",
            )
        )
    return items


def _split_combined_statement_and_rubric(text: str) -> tuple[str, str] | None:
    """Split a combined statement+rubric PDF at the second SUBIECTUL I header."""
    matches = list(re.finditer(r"(?m)^\s*SUBIECTUL\s+I\b", text, re.IGNORECASE))
    if len(matches) >= 2:
        split_pos = matches[1].start()
        left, right = text[:split_pos].strip(), text[split_pos:].strip()
        if len(left) >= 200 and len(right) >= 200:
            return left, right
    return None


def parse_exam_pair(subiect_pdf: Path, barem_pdf: Path | None) -> list[BacItem]:
    """Route a discovered PDF pair to the corresponding discipline parser."""
    meta = infer_metadata(subiect_pdf)
    is_hist = str(meta["profil"]) == "istoric"
    var_text = extract_pdf_text(subiect_pdf, keep_varianta=is_hist)
    bar_text = extract_pdf_text(barem_pdf) if barem_pdf is not None else None

    # Handle combined PDFs where statement and rubric are merged in the same file
    if not is_hist and bar_text and var_text == bar_text:
        split = _split_combined_statement_and_rubric(var_text)
        if split:
            var_text, bar_text = split

    materie = meta["materie"]
    if is_hist:
        return parse_historical_matematica(var_text, meta)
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
        norm = re.sub(r"\s+", " ", it.cerinta_text.lower()).strip()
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

    try:
        items = run_pipeline(
            raw_dir=args.raw_dir,
            output_path=args.output,
            include_historical=args.include_historical,
        )
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
    print(f"\n[OK] Pipeline completed. Total records in {args.output}: {len(items)}")


if __name__ == "__main__":
    main()
