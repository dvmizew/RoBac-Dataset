"""Automated unit test suite for the RoBac-Eval pipeline.

Covers:
- Pydantic v2 data model validation (BacItem, enum string serialization).
- Legacy diacritic normalization and institutional noise stripping.
- Metadata inference, rubric alignment, deduplication, and parser edge cases.
- JSONL serialization roundtrip.
- Dataset statistics (including empty dataset guard).
- Baseline classifier training, out-of-fold evaluation, and OOD fallback.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from src.baseline import evaluate_baseline, predict_prompt, train_baseline
from src.models import (
    BacItem,
    Discipline,
    ExamSection,
    ExamSession,
    Profile,
    load_jsonl,
    save_jsonl,
)
from src.parser import (
    _append_script,
    _clean_rubric,
    _deduplicate_items,
    clean_institutional_noise,
    extract_pdf_text,
    infer_metadata,
    parse_generic_discipline,
    parse_historical_matematica,
    parse_informatica,
    parse_matematica,
    parse_romana,
)
from src.stats import compute_statistics, print_summary_report


class TestBacItemModel(unittest.TestCase):
    """Tests for Pydantic v2 schema constraints on BacItem."""

    def test_valid_bac_item(self) -> None:
        item = BacItem(
            id="bac_2024_iunie_matematica_mate_info_s1_ex1",
            an=2024,
            sesiune=ExamSession.IUNIE_IULIE,
            materie=Discipline.MATEMATICA,
            profil=Profile.MATE_INFO,
            sectiune=ExamSection.SUBIECTUL_I,
            numar_cerinta="1",
            context_suport=None,
            cerinta_text="Arătați că 2 + 2 = 4.",
            barem_text="Calcul direct: 2 + 2 = 4 (5p).",
            puncte=5.0,
            topic_curricular="Algebră elementară",
        )
        self.assertEqual(item.id, "bac_2024_iunie_matematica_mate_info_s1_ex1")
        self.assertEqual(str(item.materie), "Matematica")
        self.assertEqual(str(item.sectiune), "Subiectul I")

    def test_barem_text_allows_none(self) -> None:
        item = BacItem(
            id="bac_1895_iunie_matematica_istoric_full",
            an=1895,
            sesiune="iunie-iulie",
            materie="Matematica",
            profil="istoric",
            sectiune="Subiectul I",
            numar_cerinta="full",
            cerinta_text="Sa se afle valoarea lui h si k.",
            barem_text=None,
            puncte=90.0,
            topic_curricular="Matematica - Subiect complet",
        )
        self.assertIsNone(item.barem_text)

    def test_invalid_id_prefix(self) -> None:
        with self.assertRaises(ValueError):
            BacItem(
                id="invalid_id_format",
                an=2024,
                sesiune="iunie-iulie",
                materie="Matematica",
                profil="mate-info",
                sectiune="Subiectul I",
                numar_cerinta="1",
                cerinta_text="Test statement",
                barem_text="Test rubric",
                puncte=5.0,
                topic_curricular="Topic",
            )

    def test_negative_or_zero_points(self) -> None:
        with self.assertRaises(ValidationError):
            BacItem(
                id="bac_2024_iunie_matematica_mate_info_s1_ex1",
                an=2024,
                sesiune="iunie-iulie",
                materie="Matematica",
                profil="mate-info",
                sectiune="Subiectul I",
                numar_cerinta="1",
                cerinta_text="Test statement",
                barem_text="Test rubric",
                puncte=0.0,
                topic_curricular="Topic",
            )

    def test_invalid_year_out_of_bounds(self) -> None:
        with self.assertRaises(ValidationError):
            BacItem(
                id="bac_1800_iunie_matematica_mate_info_s1_ex1",
                an=1800,
                sesiune="iunie-iulie",
                materie="Matematica",
                profil="mate-info",
                sectiune="Subiectul I",
                numar_cerinta="1",
                cerinta_text="Test statement",
                barem_text="Test rubric",
                puncte=5.0,
                topic_curricular="Topic",
            )


class TestParserAndCleaning(unittest.TestCase):
    """Tests for diacritic normalization, boilerplate removal, metadata, and parsing."""

    def test_normalizes_legacy_cedillas_and_strips_headers(self) -> None:
        raw = (
            "Ministerul Educaţiei, Cercetării şi Inovării\n"
            "Centrul Naţional pentru Curriculum şi Evaluare\n"
            "Varianta 017\n"
            "ScrieŃi noŃiunile corecte.\n"
            "Pagina 1 din 3"
        )
        cleaned = clean_institutional_noise(raw)
        self.assertEqual(cleaned, "Scrieți noțiunile corecte.")

    def test_infer_metadata_prefers_directory_discipline(self) -> None:
        p = Path("data/raw/Informatica/mate-info/2021_iunie_iulie_informatica_mate_info_var_01.pdf")
        meta = infer_metadata(p)
        self.assertEqual(meta["an"], 2021)
        self.assertEqual(meta["materie"], "Informatica")
        self.assertEqual(meta["profil"], "mate-info")
        self.assertEqual(meta["sesiune"], "iunie-iulie")

    def test_parse_romana_keeps_full_subiectul_ib_prompt(self) -> None:
        var_text = (
            "SUBIECTUL I\n"
            "Citește următorul fragment:\nUn text literar scurt.\n"
            "A. Scrie pe foaia de examen raspunsurile:\n"
            "1. Indică sensul din text al secvenței date. 6 puncte\n"
            "B. Redactează un text de minimum 150 de cuvinte, în care să argumentezi dacă lectura ajută.\n"
            "SUBIECTUL al II-lea\nAlte cerinte"
        )
        bar_text = (
            "A. (30 de puncte)\n"
            "1. Indicarea sensului secvenței - 4 puncte; formularea în enunț - 2 puncte.\n"
            "B. (20 de puncte)\n"
            "Formularea ipotezei - 2p; argumentare - 12p.\n"
            "SUBIECTUL al II-lea\n"
        )
        meta: dict[str, str | int] = {
            "an": 2024,
            "sesiune": "iunie-iulie",
            "materie": "Limba si literatura romana",
            "profil": "real",
        }
        items = parse_romana(var_text, bar_text, meta)
        ib = [it for it in items if it.numar_cerinta == "Subiectul I.B"]
        self.assertEqual(len(ib), 1)
        self.assertTrue(ib[0].cerinta_text.startswith("Redactează un text de minimum 150 de cuvinte"))

    def test_parse_informatica_no_fake_rubric_and_strict_numbers(self) -> None:
        var_text = (
            "SUBIECTUL I\n"
            "1. Indicați valoarea expresiei C++ (2021 % 10) + 2.\n"
            "2021. Aceasta nu este o cerinta reala.\n"
            "SUBIECTUL al II-lea\n"
        )
        meta: dict[str, str | int] = {
            "an": 2021,
            "sesiune": "iunie-iulie",
            "materie": "Informatica",
            "profil": "mate-info",
        }
        items = parse_informatica(var_text, None, meta)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].numar_cerinta, "1")
        self.assertIsNone(items[0].barem_text)

    def test_parse_matematica_ignores_large_numbers(self) -> None:
        var_text = (
            "SUBIECTUL I\n"
            "1. Rezolvați în mulțimea numerelor reale ecuația 2x + 4 = 10.\n"
            "81112337. Numar random din enunt.\n"
            "SUBIECTUL al II-lea\n"
        )
        meta: dict[str, str | int] = {
            "an": 2024,
            "sesiune": "iunie-iulie",
            "materie": "Matematica",
            "profil": "mate-info",
        }
        items = parse_matematica(var_text, None, meta)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].numar_cerinta, "1")
        self.assertIsNone(items[0].barem_text)

    def test_deduplicate_prefers_item_with_rubric(self) -> None:
        a = BacItem(
            id="bac_2024_iunie_mate_real_s1_ex1",
            an=2024,
            sesiune="iunie-iulie",
            materie="Matematica",
            profil="real",
            sectiune="Subiectul I",
            numar_cerinta="1",
            cerinta_text="Rezolvați ecuația x + 1 = 2.",
            barem_text=None,
            puncte=5.0,
            topic_curricular="Algebră",
        )
        b = a.model_copy(
            update={"id": "bac_2024_iunie_mate_general_s1_ex1", "barem_text": "x = 1 (5p)"}
        )
        deduped = _deduplicate_items([a, b])
        self.assertEqual(len(deduped), 1)
        self.assertEqual(deduped[0].barem_text, "x = 1 (5p)")

    def test_infer_metadata_2025_speciala_not_modele(self) -> None:
        p = Path("data/raw/Biologie/anatomie/2025_speciala_biologie_anatomie_var_01.pdf")
        meta = infer_metadata(p)
        self.assertEqual(meta["an"], 2025)
        self.assertEqual(meta["sesiune"], "sesiunea-speciala")

    def test_parse_matematica_same_line_5p_and_subiectul_ii_boundary(self) -> None:
        var_text = (
            "SUBIECTUL I\n"
            "5p 1. Arătați că numărul 2 + 2 este egal cu 4.\n"
            "5p 2. Determinați soluția reală a ecuației x + 3 = 5.\n"
            "SUBIECTUL II\n"
            "1. Aceasta nu trebuie să apară în Subiectul I.\n"
        )
        meta: dict[str, str | int] = {
            "an": 2012,
            "sesiune": "august-septembrie",
            "materie": "Matematica",
            "profil": "mate-info",
        }
        items = parse_matematica(var_text, None, meta)
        self.assertEqual(len(items), 2)
        self.assertNotIn("SUBIECTUL II", items[1].cerinta_text)

    def test_parse_informatica_pre2019_ex2_is_26p(self) -> None:
        var_text = (
            "SUBIECTUL I\n"
            "1. Indicați valoarea expresiei C++ 5 + 3 * 2.\n"
            "2. Se consideră algoritmul de mai jos:\n"
            "a) Scrieți valoarea afișată (6p.)\n"
            "b) Scrieți un set de date de intrare (6p.)\n"
            "SUBIECTUL II\n"
        )
        bar_text = (
            "SUBIECTUL I\n"
            "1. b\n"
            "2. a) Pentru răspuns corect 10 (6p); b) Exemplu valid (6p).\n"
            "SUBIECTUL II\n"
        )
        meta: dict[str, str | int] = {
            "an": 2018,
            "sesiune": "august-septembrie",
            "materie": "Informatica",
            "profil": "mate-info",
        }
        items = parse_informatica(var_text, bar_text, meta)
        self.assertEqual(len(items), 2)
        self.assertEqual(items[1].puncte, 26.0)
        self.assertNotEqual(items[1].barem_text, "Răspuns corect: a (4 puncte)")

    def test_parse_generic_extracts_explicit_section_points(self) -> None:
        var_text = (
            "SUBIECTUL I (40 de puncte)\n"
            "Scrieți pe foaia de examen termenii corecți pentru chimie anorganică.\n"
            "SUBIECTUL al II-lea (25 de puncte)\n"
            "Calculați masa molară a substanței date în problemă.\n"
        )
        meta: dict[str, str | int] = {
            "an": 2024,
            "sesiune": "iunie-iulie",
            "materie": "Chimie",
            "profil": "anorganica",
        }
        items = parse_generic_discipline(var_text, None, meta)
        self.assertEqual([it.puncte for it in items], [40.0, 25.0])

    def test_clean_rubric_rejects_near_identical_copy(self) -> None:
        prompt = "Rezolvați în mulțimea numerelor reale ecuația x^2 - 4 = 0."
        self.assertIsNone(_clean_rubric(prompt + " 5p", prompt))

    def test_corrupt_pdf_returns_empty_string_without_crash(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_pdf = Path(tmpdir) / "corrupt.pdf"
            bad_pdf.write_bytes(b"NOT A VALID PDF FILE")
            self.assertEqual(extract_pdf_text(bad_pdf), "")

    def test_parse_fizica_splits_areas_before_subiectul_i(self) -> None:
        var_text = (
            "A. MECANICĂ\nSUBIECTUL I\n"
            + "Un corp de masă m se deplasează uniform accelerat pe un plan înclinat cu frecare. " * 2
            + "\nB. ELEMENTE DE TERMODINAMICĂ\nSUBIECTUL I\n"
            + "Un gaz ideal monoatomic trece printr-o transformare izotermă la temperatura T. " * 2
            + "\n"
        )
        meta: dict[str, str | int] = {
            "an": 2024,
            "sesiune": "iunie-iulie",
            "materie": "Fizica",
            "profil": "teoretic",
        }
        items = parse_generic_discipline(var_text, None, meta)
        self.assertEqual(len(items), 2)
        self.assertEqual([it.sectiune for it in items], ["Subiectul A", "Subiectul B"])

    def test_parse_historical_matematica_splits_variants_and_fixes_latex(self) -> None:
        raw = (
            "Varianta 1\nS˘a se rezolve ecuat¸ia x^2 - 4 = 0 ˆın mult¸imea numerelor reale si sa se verifice solutiile.\n"
            "Varianta 2\nS˘a se calculeze derivata funct¸iei f(x) = x^3 + 2x pe R si sa se studieze monotonia.\n"
        )
        meta: dict[str, str | int] = {
            "an": 1998,
            "sesiune": "iunie-iulie",
            "materie": "Matematica",
            "profil": "istoric",
        }
        items = parse_historical_matematica(raw, meta)
        self.assertEqual(len(items), 2)
        self.assertIn("Să se rezolve ecuația", items[0].cerinta_text)
        self.assertIsNone(items[0].barem_text)

    def test_pua_symbol_normalization(self) -> None:
        raw = "F \uf03d m \uf0d7 a, \uf044x \uf03e 0, \uf06d \uf040 0,2, \uf061 \uf03d 30\uf0b0"
        cleaned = clean_institutional_noise(raw)
        self.assertEqual(cleaned, "F = m × a, Δx > 0, μ ≅ 0,2, α = 30°")

    def test_append_script_merges_superscripts_and_subscripts(self) -> None:
        tok = _append_script("5", "^", "3")
        tok = _append_script(tok, "^", "x")
        tok = _append_script(tok, "^", "+2")
        self.assertEqual(tok, "5^{3x+2}")
        sub = _append_script(_append_script("a", "_", "1"), "_", "0")
        self.assertEqual(sub, "a_{10}")

    def test_layout_extraction_preserves_inline_math(self) -> None:
        sample_pdf = Path(
            "data/raw/Matematica/mate-info/E_c_matematica_M_mate-info_2024_var_10_LRO.pdf"
        )
        if not sample_pdf.exists():
            self.skipTest("2024 Math PDF not downloaded locally")
        txt = extract_pdf_text(sample_pdf)
        self.assertIn("2lg100 + lg2 + lg5 = 5", txt)
        self.assertIn("5^{3x}", txt)
        self.assertIn("π/4", txt)

    def test_font_metric_diacritic_recovery_on_2014_pdf(self) -> None:
        bio_pdf = Path(
            "data/raw/Biologie/vegetala-si-animala/2014_model_biologie_vegetala_si_animala_var_01.pdf"
        )
        if not bio_pdf.exists():
            self.skipTest("2014 Biology model PDF not downloaded locally")
        txt = extract_pdf_text(bio_pdf)
        self.assertIn("Scrieți, pe foaia de examen, noțiunile", txt)
        self.assertNotIn("Ministerul Educa", txt)

    def test_parse_matematica_supports_parenthesis_rubric_numbering(self) -> None:
        var_text = "SUBIECTUL I\n5p 1. Rezolvați ecuația x^2 - 1 = 0.\nSUBIECTUL II\n"
        bar_text = "SUBIECTUL I\n1) x^2 = 1 => x = ±1 5p\nSUBIECTUL II\n"
        meta: dict[str, str | int] = {
            "an": 2010,
            "sesiune": "modele",
            "materie": "Matematica",
            "profil": "pedagogic",
        }
        items = parse_matematica(var_text, bar_text, meta)
        self.assertEqual(len(items), 1)
        self.assertIsNotNone(items[0].barem_text)
        assert items[0].barem_text is not None
        self.assertIn("x = ±1", items[0].barem_text)


class TestJsonlRoundtrip(unittest.TestCase):
    """Tests for saving and loading JSONL files."""

    def test_save_and_load_roundtrip(self) -> None:
        item = BacItem(
            id="bac_2024_iunie_informatica_mate_info_s1_ex1",
            an=2024,
            sesiune="iunie-iulie",
            materie="Informatica",
            profil="mate-info",
            sectiune="Subiectul I",
            numar_cerinta="1",
            cerinta_text="Ce afișează algoritmul?",
            barem_text="Răspuns corect: b",
            puncte=4.0,
            topic_curricular="Algoritmi",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.jsonl"
            save_jsonl([item], path)
            loaded = load_jsonl(path)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0], item)


class TestBaselineAndStats(unittest.TestCase):
    """Tests for dataset stats and baseline classifier."""

    def test_empty_stats_does_not_crash(self) -> None:
        stats = compute_statistics([])
        self.assertEqual(stats["total"], 0)
        print_summary_report(stats, "empty.jsonl")

    def test_sample_dataset_baseline_and_ood(self) -> None:
        sample_path = Path(__file__).resolve().parent.parent / "data/sample.jsonl"
        if not sample_path.exists():
            self.skipTest("data/sample.jsonl not present")

        items = load_jsonl(sample_path)
        self.assertGreater(len(items), 10)

        clf = train_baseline(sample_path, run_cv=False)
        self.assertIsNotNone(clf)
        assert clf is not None
        self.assertIn("Out-of-Domain", predict_prompt(clf, ""))
        self.assertIn("Out-of-Domain", predict_prompt(clf, "   "))
        self.assertIn("Out-of-Domain", predict_prompt(clf, "xyzzy blarg"))

        eval_res = evaluate_baseline(sample_path)
        self.assertIsNotNone(eval_res)
        assert eval_res is not None
        splits, report = eval_res
        self.assertGreaterEqual(splits, 2)
        self.assertIn("accuracy", report)


if __name__ == "__main__":
    unittest.main()
