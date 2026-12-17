"""Crawler for Romanian Baccalaureate exam PDFs.

Downloads official Subiect and Barem PDF pairs from subiecte.ro (2008-2027,
default) or edu.ro + Wayback Machine mirrors (2012-2026), organizing files
into data/raw/<Discipline>/<Profile>/.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import logging
import re
import zipfile
from pathlib import Path
from typing import TypedDict
from urllib.parse import unquote, urljoin

import httpx
from bs4 import BeautifulSoup

REPO_ROOT = Path(__file__).resolve().parent.parent
logger = logging.getLogger("RoBac.Crawler")

MINORITY_LANG_MARKERS = (
    "_lma",
    "_lge",
    "_lsr",
    "_lsk",
    "_lua",
    "_lcr",
    "_lit",
    "_ltr",
    "maghiara",
    "germana",
    "minoritat",
)


class DisciplineRule(TypedDict):
    zip_keywords: list[str]
    var_any: list[str]
    var_prefer: list[str]


DISCIPLINE_RULES: dict[str, DisciplineRule] = {
    "Romana": {
        "zip_keywords": ["e_a_", "ea_", "llr", "romana"],
        "var_any": ["romana"],
        "var_prefer": ["real"],
    },
    "Matematica": {
        "zip_keywords": ["e_c_", "ec_", "matematica"],
        "var_any": ["matematica", "mate_"],
        "var_prefer": ["mate-info", "m_mate"],
    },
    "Istorie": {
        "zip_keywords": ["e_c_", "ec_", "istorie"],
        "var_any": ["istorie"],
        "var_prefer": ["lro"],
    },
    "Informatica": {
        "zip_keywords": ["e_d_", "ed_", "informatica"],
        "var_any": ["informatica"],
        "var_prefer": ["mi_c", "sp_mi", "lro"],
    },
    "Fizica": {
        "zip_keywords": ["e_d_", "ed_", "fizica"],
        "var_any": ["fizica"],
        "var_prefer": ["teoretic", "lro"],
    },
    "Chimie": {
        "zip_keywords": ["e_d_", "ed_", "chimie"],
        "var_any": ["chimie"],
        "var_prefer": ["organica", "lro"],
    },
    "Biologie": {
        "zip_keywords": ["e_d_", "ed_", "biologie", "anat", "bio_"],
        "var_any": ["anat_fiz", "bio_veg", "biologie"],
        "var_prefer": ["anat_fiz", "lro"],
    },
    "Geografie": {
        "zip_keywords": ["e_d_", "ed_", "geografie"],
        "var_any": ["geografie"],
        "var_prefer": ["lro"],
    },
    "Logica": {
        "zip_keywords": ["e_d_", "ed_", "logica"],
        "var_any": ["logica"],
        "var_prefer": ["lro"],
    },
    "Psihologie": {
        "zip_keywords": ["e_d_", "ed_", "psihologie"],
        "var_any": ["psihologie"],
        "var_prefer": ["lro"],
    },
    "Economie": {
        "zip_keywords": ["e_d_", "ed_", "economie"],
        "var_any": ["economie"],
        "var_prefer": ["lro"],
    },
    "Sociologie": {
        "zip_keywords": ["e_d_", "ed_", "sociologie"],
        "var_any": ["sociologie"],
        "var_prefer": ["lro"],
    },
    "Filosofie": {
        "zip_keywords": ["e_d_", "ed_", "filosofie", "filozofie"],
        "var_any": ["filosofie", "filozofie"],
        "var_prefer": ["lro"],
    },
}

ALL_DISCIPLINES = list(DISCIPLINE_RULES.keys())
DEFAULT_YEARS = list(range(2012, 2027))


def get_year_candidate_urls(year: int) -> list[str]:
    """Build candidate official CNPEE entry point URLs for a calendar year."""
    return [
        f"http://subiecte{year}.edu.ro/{year}/bacalaureat/Subiecte_si_bareme/",
        f"http://subiecte.edu.ro/{year}/bacalaureat/Subiecte_si_bareme/",
    ]


def find_wayback_snapshot(client: httpx.Client, target_url: str) -> str | None:
    """Query Internet Archive Wayback Machine (available API + CDX fallback)."""
    api_url = f"http://archive.org/wayback/available?url={target_url}"
    try:
        resp = client.get(api_url, timeout=10.0)
        if resp.status_code == 200:
            data = resp.json()
            snap = data.get("archived_snapshots", {}).get("closest")
            if snap and snap.get("available") and snap.get("url"):
                return str(snap["url"])
    except (httpx.HTTPError, OSError, ValueError) as exc:
        logger.debug("Wayback available lookup failed for %s: %s", target_url, exc)

    cdx_url = (
        f"https://web.archive.org/cdx/search/cdx?url={target_url}"
        "&output=json&limit=1&filter=statuscode:200&fl=timestamp,original"
    )
    try:
        resp = client.get(cdx_url, timeout=12.0)
        if resp.status_code == 200:
            rows = resp.json()
            if isinstance(rows, list) and len(rows) > 1:
                timestamp, original = rows[1][0], rows[1][1]
                return f"https://web.archive.org/web/{timestamp}/{original}"
    except (httpx.HTTPError, OSError, ValueError, IndexError) as exc:
        logger.debug("Wayback CDX lookup failed for %s: %s", target_url, exc)

    return None


def _extract_zip_links(html: str, base_url: str) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")
    links: list[str] = []
    seen: set[str] = set()
    for a in soup.find_all("a", href=True):
        href_val = a.get("href")
        if isinstance(href_val, str) and href_val.strip().lower().endswith(".zip"):
            full = urljoin(base_url, href_val.strip())
            if full not in seen:
                seen.add(full)
                links.append(full)
    return links


def find_matching_zip_urls(client: httpx.Client, year: int) -> list[str]:
    """Find all candidate exam zip packages on the ministry session index.

    Attempts direct HTTP access first; falls back to Wayback Machine snapshots
    for historical archived years (e.g. 2012-2023).
    """
    candidates = get_year_candidate_urls(year)

    # 1. Try direct ministry portals
    for base_url in candidates:
        try:
            resp = client.get(base_url, timeout=10.0)
            if resp.status_code == 200:
                urls = _extract_zip_links(resp.text, base_url)
                if urls:
                    return urls
        except (httpx.HTTPError, OSError):
            continue

    # 2. Fallback to Wayback Machine for historical years
    logger.info("[%d] Direct portal unavailable; querying Wayback Machine...", year)
    for base_url in candidates:
        snapshot_url = find_wayback_snapshot(client, base_url)
        if not snapshot_url:
            continue
        try:
            resp = client.get(snapshot_url, timeout=25.0)
            if resp.status_code == 200:
                urls = _extract_zip_links(resp.text, snapshot_url)
                if urls:
                    logger.info(
                        "[%d] Discovered %d archives via Wayback mirror.",
                        year,
                        len(urls),
                    )
                    return urls
        except (httpx.HTTPError, OSError) as exc:
            logger.warning("[%d] Error fetching Wayback snapshot: %s", year, exc)

    return []


def _find_rubric_in_zip(var_lower: str, name_map: dict[str, str]) -> str | None:
    """Locate the matching rubric PDF filename inside a zip archive."""
    cand_patterns = [
        re.sub(r"_(?:c|pascal)_var_", "_bar_", var_lower, flags=re.IGNORECASE),
        var_lower.replace("_var_", "_bar_"),
        var_lower.replace("var_", "bar_"),
    ]
    for cand in cand_patterns:
        if cand != var_lower and cand in name_map:
            return name_map[cand]

    # Fallback: match same stem prefix + _bar_ (for C/Pascal variants sharing one rubric)
    var_base = Path(var_lower).name
    m = re.search(r"(.+?)_var_(\d+)", var_base)
    if m:
        prefix, num = m.group(1), m.group(2)
        prefix_clean = re.sub(r"_(c|pascal)$", "", prefix)
        for k_low, orig in name_map.items():
            k_base = Path(k_low).name
            if (
                f"_bar_{num}" in k_base
                and k_base.startswith(prefix_clean[:12])
                and not any(mk in k_base for mk in MINORITY_LANG_MARKERS)
            ):
                return orig
    return None


def extract_discipline_from_zip(
    zip_bytes: bytes,
    discipline: str,
    output_dir: Path,
) -> tuple[Path, Path] | None:
    """Extract matching statement and rubric PDF pair from an in-memory zip archive."""
    rules = DISCIPLINE_RULES[discipline]
    try:
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    except zipfile.BadZipFile as exc:
        logger.warning("Corrupt zip archive for %s: %s", discipline, exc)
        return None

    with zf as z:
        name_map = {n.lower(): n for n in z.namelist()}
        candidates: list[tuple[int, str, str]] = []

        for name in z.namelist():
            lower = name.lower()
            base = Path(lower).name
            if not base.endswith(".pdf"):
                continue
            if "var_" not in base:
                continue
            if any(mk in base for mk in MINORITY_LANG_MARKERS):
                continue
            if not any(kw in base for kw in rules["var_any"]):
                continue

            bar_entry = _find_rubric_in_zip(lower, name_map)
            if not bar_entry:
                continue

            score = sum(1 for pref in rules["var_prefer"] if pref in base)
            candidates.append((score, name, bar_entry))

        if candidates:
            candidates.sort(key=lambda x: (-x[0], x[1]))
            _, var_entry, bar_entry = candidates[0]
            subiect_path = output_dir / Path(var_entry).name
            barem_path = output_dir / Path(bar_entry).name
            subiect_path.write_bytes(z.read(var_entry))
            barem_path.write_bytes(z.read(bar_entry))
            return subiect_path, barem_path

    return None


def _prioritize_zips(zips: list[str]) -> list[str]:
    """Sort candidate zips to prefer primary summer session over reserve/special."""

    def sort_key(u: str) -> tuple[int, int, str]:
        low = u.lower()
        is_rezerva = 1 if "rezerv" in low else 0
        if "iulie" in low or "iunie" in low:
            ses_rank = 0
        elif "aug" in low or "toamna" in low:
            ses_rank = 1
        elif "special" in low:
            ses_rank = 2
        else:
            ses_rank = 3
        return (is_rezerva, ses_rank, low)

    return sorted(zips, key=sort_key)


def crawl_year(
    client: httpx.Client,
    year: int,
    disciplines: list[str],
    raw_root: Path = REPO_ROOT / "data/raw",
) -> dict[str, tuple[Path, Path]]:
    """Crawl exam pairs for a calendar year with per-year in-memory ZIP caching."""
    output_dir = raw_root / str(year)
    output_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, tuple[Path, Path]] = {}

    candidate_zips = find_matching_zip_urls(client, year)
    if not candidate_zips:
        logger.warning("[%d] No exam zip archives discovered on server.", year)
        return results

    zip_cache: dict[str, bytes | None] = {}

    for disc in disciplines:
        if disc not in DISCIPLINE_RULES:
            logger.warning("Unknown discipline '%s', skipping.", disc)
            continue

        rules = DISCIPLINE_RULES[disc]
        relevant = _prioritize_zips(
            [
                z
                for z in candidate_zips
                if any(kw in z.lower() for kw in rules["zip_keywords"])
            ]
        )

        for zip_url in relevant:
            if zip_url not in zip_cache:
                logger.info("[%d] Downloading %s", year, zip_url.split("/")[-1])
                try:
                    resp = client.get(zip_url, timeout=40.0)
                    zip_cache[zip_url] = resp.content if resp.status_code == 200 else None
                except (httpx.HTTPError, OSError) as exc:
                    logger.warning("[%d] Error downloading %s: %s", year, zip_url, exc)
                    zip_cache[zip_url] = None

            zip_bytes = zip_cache[zip_url]
            if not zip_bytes:
                continue

            pair = extract_discipline_from_zip(zip_bytes, disc, output_dir)
            if pair:
                subiect, barem = pair
                logger.info(
                    "[%d - %s] Extracted %s and %s",
                    year,
                    disc,
                    subiect.name,
                    barem.name,
                )
                results[disc] = pair
                break

    return results


SUBIECTE_RO_SLUG_MAP: dict[str, tuple[str, str]] = {
    "matematica-mate-info": ("Matematica", "mate-info"),
    "matematica-stiintele-naturii": ("Matematica", "stiinte-ale-naturii"),
    "matematica-tehnologic": ("Matematica", "tehnologic"),
    "matematica-pedagogic": ("Matematica", "pedagogic"),
    "informatica-mate-info": ("Informatica", "mate-info"),
    "informatica-stiintele-naturii": ("Informatica", "stiinte-ale-naturii"),
    "romana-real": ("Limba si literatura romana", "real"),
    "romana-uman": ("Limba si literatura romana", "umanist"),
    "istorie": ("Istorie", "umanist"),
    "fizica-teoretic": ("Fizica", "teoretic"),
    "fizica-tehnologic": ("Fizica", "tehnologic"),
    "chimie-organica": ("Chimie", "organica"),
    "chimie-anorganica": ("Chimie", "anorganica"),
    "biologie-anatomie": ("Biologie", "anatomie"),
    "biologie-vegetala-si-animala": ("Biologie", "vegetala-si-animala"),
    "geografie": ("Geografie", "general"),
    "logica": ("Logica", "general"),
    "psihologie": ("Psihologie", "general"),
    "economie": ("Economie", "general"),
    "sociologie": ("Sociologie", "general"),
    "filosofie": ("Filosofie", "general"),
    "limbi-straine-engleza": ("Limba engleza", "general"),
    "limbi-straine-franceza": ("Limba franceza", "general"),
    "limbi-straine-germana": ("Limba germana", "general"),
}


async def _fetch_subiecte_ro_session(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    url: str,
    raw_root: Path,
) -> tuple[bool, bool]:
    """Fetch one session page from subiecte.ro and save statement/rubric PDFs."""
    parts = url.rstrip("/").split("/")
    year, slug, session = parts[-3], parts[-2], parts[-1]
    materie, profil = SUBIECTE_RO_SLUG_MAP.get(
        slug, (slug.replace("-", " ").title(), "general")
    )
    out_dir = raw_root / materie / profil
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = f"{year}_{session}_{slug}".replace("-", "_")
    var_path = out_dir / f"{stem}_var_01.pdf"
    bar_path = out_dir / f"{stem}_bar_01.pdf"
    if var_path.exists() and bar_path.exists():
        return True, True

    async with sem:
        try:
            resp = await client.get(url, timeout=20.0)
            if resp.status_code != 200:
                return False, False
            raw_files = re.findall(r"file=([^&\"'\s]+)", resp.text)
            file_paths = [unquote(f) for f in raw_files if "/fisiere/" in unquote(f)]
            if not file_paths:
                return False, False

            var_file = file_paths[0]
            bar_file = file_paths[1] if len(file_paths) > 1 else None

            if not bar_file:
                r_bar = await client.get(f"{url}/barem", timeout=20.0)
                if r_bar.status_code == 200:
                    bar_files = [
                        unquote(f)
                        for f in re.findall(r"file=([^&\"'\s]+)", r_bar.text)
                        if "/fisiere/" in unquote(f)
                    ]
                    if bar_files:
                        bar_file = bar_files[0]

            got_var = var_path.exists()
            got_bar = bar_path.exists()

            if not got_var and var_file:
                rv = await client.get(
                    urljoin("https://subiecte.ro", var_file), timeout=30.0
                )
                if rv.status_code == 200 and rv.content.startswith(b"%PDF"):
                    var_path.write_bytes(rv.content)
                    got_var = True

            if not got_bar and bar_file:
                rb = await client.get(
                    urljoin("https://subiecte.ro", bar_file), timeout=30.0
                )
                if rb.status_code == 200 and rb.content.startswith(b"%PDF"):
                    bar_path.write_bytes(rb.content)
                    got_bar = True

            return got_var, got_bar
        except (httpx.HTTPError, OSError) as exc:
            logger.debug("Failed fetching %s: %s", url, exc)
            return False, False


async def crawl_subiecte_ro(
    raw_root: Path = REPO_ROOT / "data/raw",
    concurrency: int = 12,
) -> tuple[int, int]:
    """Download all historical Baccalaureate exams (2008-2027) from subiecte.ro."""
    headers = {"User-Agent": "Mozilla/5.0"}
    async with httpx.AsyncClient(
        follow_redirects=True, timeout=30.0, headers=headers
    ) as client:
        r = await client.get("https://subiecte.ro/sitemap.xml")
        r.raise_for_status()
        urls = re.findall(r"<loc>(https://subiecte\.ro/bac/20\d\d/[^<]+)</loc>", r.text)
        session_urls = sorted(
            {
                u.rstrip("/")
                for u in urls
                if len(u.rstrip("/").split("/")) == 7 and not u.rstrip("/").endswith("/barem")
            }
        )
        logger.info("Discovered %d session pages on subiecte.ro", len(session_urls))

        sem = asyncio.Semaphore(concurrency)
        results = await asyncio.gather(
            *[
                _fetch_subiecte_ro_session(client, sem, u, raw_root)
                for u in session_urls
            ]
        )
        n_var = sum(1 for v, _ in results if v)
        n_bar = sum(1 for _, b in results if b)
        return n_var, n_bar


def _classify_eb_entry(entry_path: str) -> tuple[str, str]:
    """Map an E_b archive PDF path to (Discipline, Profile)."""
    low = entry_path.lower()
    if "maghiara" in low:
        prof = "umanist" if "uman" in low else "real"
        return "Limba si literatura maghiara", prof
    if "germana" in low:
        return "Limba si literatura germana materna", "general"
    if "sarba" in low:
        return "Limba si literatura sarba", "general"
    if "slovaca" in low:
        return "Limba si literatura slovaca", "general"
    if "croata" in low:
        return "Limba si literatura croata", "general"
    if "turca" in low:
        return "Limba si literatura turca", "general"
    if "ucraineana" in low:
        return "Limba si literatura ucraineana", "general"
    if "italiana" in low:
        return "Limba si literatura italiana materna", "general"
    if "cultura_spaniola" in low or "spaniola" in low:
        return "Cultura spaniola", "bilingv"
    return "Bacalaureat francofon DNL", "dnl"


def crawl_eb_edu_ro(
    years: list[int],
    raw_root: Path = REPO_ROOT / "data/raw",
) -> int:
    """Download all Proba E.b (mother tongues, Spanish culture, Francophone DNL) pairs."""
    saved = 0
    with httpx.Client(follow_redirects=True, timeout=40.0) as client:
        for year in years:
            zips = find_matching_zip_urls(client, year)
            eb_zips = [z for z in zips if "e_b" in z.lower() or "eb_" in z.lower()]
            for z_url in eb_zips:
                logger.info("[%d - E_b] Downloading %s", year, z_url.split("/")[-1])
                try:
                    resp = client.get(z_url, timeout=40.0)
                    if resp.status_code != 200:
                        continue
                    zf = zipfile.ZipFile(io.BytesIO(resp.content))
                except (httpx.HTTPError, OSError, zipfile.BadZipFile) as exc:
                    logger.warning("[%d - E_b] Failed %s: %s", year, z_url, exc)
                    continue

                with zf as z:
                    name_map = {n.lower(): n for n in z.namelist()}
                    for name in z.namelist():
                        low = name.lower()
                        base = Path(low).name
                        if not base.endswith(".pdf") or "var_" not in base:
                            continue
                        bar_entry = _find_rubric_in_zip(low, name_map)
                        if not bar_entry:
                            continue
                        materie, profil = _classify_eb_entry(name)
                        out_dir = raw_root / materie / profil
                        out_dir.mkdir(parents=True, exist_ok=True)
                        # Prefix year if missing from filename
                        var_name = Path(name).name
                        bar_name = Path(bar_entry).name
                        if str(year) not in var_name:
                            var_name = f"{year}_{var_name}"
                            bar_name = f"{year}_{bar_name}"
                        (out_dir / var_name).write_bytes(z.read(name))
                        (out_dir / bar_name).write_bytes(z.read(bar_entry))
                        saved += 1
    return saved


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    parser = argparse.ArgumentParser(description="RoBac-Eval: Multi-Year Exam Crawler")
    parser.add_argument(
        "--source",
        choices=["subiecte-ro", "edu-ro", "eb-edu-ro"],
        default="subiecte-ro",
        help="Archive source to crawl (defaults to subiecte-ro for 2008-2027 full coverage)",
    )
    parser.add_argument(
        "--years",
        nargs="+",
        type=int,
        default=DEFAULT_YEARS,
        help="Calendar years to crawl for edu-ro source (defaults to 2012..2026)",
    )
    parser.add_argument(
        "--disciplines",
        nargs="+",
        default=ALL_DISCIPLINES,
        help=f"Target disciplines for edu-ro source (defaults to all {len(ALL_DISCIPLINES)})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data/raw",
        help="Root output directory",
    )
    args = parser.parse_args()

    if args.source == "subiecte-ro":
        print(f"Crawling full archive (2008-2027) from subiecte.ro into {args.output_dir}...")
        n_var, n_bar = asyncio.run(crawl_subiecte_ro(raw_root=args.output_dir))
        print(f"\n[DONE] subiecte.ro crawl complete: {n_var} statements, {n_bar} rubrics.")
        return

    if args.source == "eb-edu-ro":
        print(f"Crawling Proba E.b archives for years {args.years} into {args.output_dir}...")
        n_pairs = crawl_eb_edu_ro(years=args.years, raw_root=args.output_dir)
        print(f"\n[DONE] Proba E.b crawl complete: {n_pairs} statement/rubric pairs.")
        return

    print(
        f"Starting crawl for {len(args.years)} years ({min(args.years)}-{max(args.years)}) "
        f"across {len(args.disciplines)} disciplines..."
    )
    with httpx.Client(follow_redirects=True, timeout=40.0) as client:
        total_pairs = 0
        for year in args.years:
            year_results = crawl_year(
                client=client,
                year=year,
                disciplines=args.disciplines,
                raw_root=args.output_dir,
            )
            total_pairs += len(year_results)
            print(
                f"\n[OK] Year {year}: Downloaded {len(year_results)} disciplines into {args.output_dir / str(year)}:"
            )
            for disc, (subiect, barem) in year_results.items():
                print(f" - [{disc}] {subiect.name} | {barem.name}")

    print(f"\n[DONE] Total exam pairs downloaded: {total_pairs}")


if __name__ == "__main__":
    main()
