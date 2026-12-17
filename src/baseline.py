"""Baseline ML model for RoBac-Eval.

Demonstrates downstream discipline classification on exercise prompts
using a TF-IDF vectorizer and LinearSVC classifier, with stratified
cross-validation, accent normalization, and out-of-domain detection.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.svm import LinearSVC

from src.models import load_jsonl

REPO_ROOT = Path(__file__).resolve().parent.parent
logger = logging.getLogger("RoBac.Baseline")


def _build_pipeline() -> Pipeline:
    return make_pipeline(
        TfidfVectorizer(strip_accents="unicode", ngram_range=(1, 2), sublinear_tf=True),
        LinearSVC(class_weight="balanced", fit_intercept=False),
    )


def _load_features(data_path: Path) -> tuple[np.ndarray, np.ndarray, Counter[str]] | None:
    items = load_jsonl(data_path)
    if not items:
        logger.warning("No items found in %s", data_path)
        return None

    x_train = np.asarray([it.cerinta_text.strip() for it in items])
    y_train = np.asarray([str(it.materie) for it in items])
    class_counts = Counter(y_train)
    return x_train, y_train, class_counts


def train_baseline(
    data_path: Path = REPO_ROOT / "data/sample.jsonl",
    run_cv: bool = True,
) -> Pipeline | None:
    """Train baseline classifier on dataset and optionally log CV accuracy."""
    loaded = _load_features(data_path)
    if loaded is None:
        return None
    x_train, y_train, class_counts = loaded

    if len(class_counts) < 2:
        logger.warning(
            "Baseline classifier requires at least 2 distinct disciplines in dataset."
        )
        return None

    clf = _build_pipeline()
    clf.fit(x_train, y_train)

    train_acc = clf.score(x_train, y_train)
    logger.info("Baseline classifier trained on %d samples.", len(x_train))
    logger.info("Training accuracy across disciplines: %.1f%%", train_acc * 100)

    if run_cv:
        min_count = min(class_counts.values())
        if min_count >= 2:
            n_splits = min(5, min_count)
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            cv_scores = cross_val_score(clf, x_train, y_train, cv=cv, scoring="accuracy")
            logger.info(
                "%d-Fold Stratified Cross-Validation: %.1f%% (+/- %.1f%%)",
                n_splits,
                cv_scores.mean() * 100,
                cv_scores.std() * 100,
            )

    return clf


def evaluate_baseline(
    data_path: Path = REPO_ROOT / "data/sample.jsonl",
    n_splits: int = 5,
) -> tuple[int, str] | None:
    """Compute out-of-fold cross-validation metrics and classification report."""
    loaded = _load_features(data_path)
    if loaded is None:
        return None
    x_train, y_train, class_counts = loaded

    min_count = min(class_counts.values()) if class_counts else 0
    if len(class_counts) < 2 or min_count < 2:
        logger.warning(
            "Insufficient samples per class for cross-validation evaluation."
        )
        return None

    splits = min(n_splits, min_count)
    clf = _build_pipeline()
    cv = StratifiedKFold(n_splits=splits, shuffle=True, random_state=42)
    y_pred = cross_val_predict(clf, x_train, y_train, cv=cv)
    report = str(classification_report(y_train, y_pred, digits=2, zero_division=0))
    return splits, report


def predict_prompt(clf: Pipeline, prompt: str) -> str:
    """Predict discipline with out-of-domain vocabulary and margin check."""
    if not prompt.strip():
        return "Incert / Out-of-Domain (Niciun termen recunoscut din programa)"
    vec = clf.named_steps["tfidfvectorizer"].transform([prompt])
    if vec.nnz == 0:
        return "Incert / Out-of-Domain (Niciun termen recunoscut din programa)"
    scores = clf.decision_function([prompt])
    max_score = float(np.max(scores))
    if max_score < -0.5 or (vec.nnz <= 4 and max_score < 0.0):
        return "Incert / Out-of-Domain (Niciun termen recunoscut din programa)"
    return str(clf.predict([prompt])[0])


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    parser = argparse.ArgumentParser(
        description="RoBac-Eval: Baseline Discipline Classifier"
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=REPO_ROOT / "data/sample.jsonl",
        help="Path to JSONL dataset (defaults to data/sample.jsonl)",
    )
    parser.add_argument(
        "--predict",
        type=str,
        default=None,
        help="Custom exam prompt to classify live",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Print full stratified out-of-fold classification report",
    )
    args = parser.parse_args()

    try:
        clf = train_baseline(args.data, run_cv=not args.eval)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
    if clf is None:
        return

    if args.eval:
        eval_res = evaluate_baseline(args.data)
        if eval_res:
            splits, report = eval_res
            print(f"\n--- {splits}-Fold Out-of-Fold Classification Report ---")
            print(report)

    if args.predict is not None:
        pred = predict_prompt(clf, args.predict)
        print("\n--- Live Custom Prediction ---")
        print(f"Prompt    : '{args.predict}'")
        print(f"Prediction: [{pred}]")
    elif not args.eval:
        test_samples = [
            "Rezolvați în mulțimea numerelor reale ecuația logaritmică log_2(x) = 3.",
            "Scrieți un program C/C++ care citește o matrice pătratică și determină elementele pare.",
            "Redactează un eseu de minimum 400 de cuvinte despre tema iubirii într-o comedie studiată.",
        ]
        print("\n--- Live Inference Demo (Downstream Task Baseline) ---")
        for prompt in test_samples:
            pred = predict_prompt(clf, prompt)
            print(f"Prompt: '{prompt}'\n -> Predicted Discipline: [{pred}]\n")


if __name__ == "__main__":
    main()
