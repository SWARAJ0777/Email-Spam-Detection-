"""Text feature extraction and classifier construction.

The exact same scikit-learn pipeline object is used at training and inference
time, so preprocessing cannot drift between the two. TF-IDF is always fitted
inside the pipeline on training text only (no leakage).

Supported classifiers compared by ``train.py``:
  * Multinomial Naive Bayes  -- fast, strong text baseline.
  * Logistic Regression      -- linear model with smoother probabilities.

The final shipped artifact wraps the chosen classifier in
``CalibratedClassifierCV`` so ``predict_proba`` yields better-calibrated
probability *estimates* (still not a guarantee about any individual email).
"""

from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from spam_detection.config import (
    CALIBRATION_CV,
    CALIBRATION_METHOD,
    RANDOM_STATE,
    TFIDF_DEFAULTS,
)

MODEL_NAIVE_BAYES = "Multinomial Naive Bayes"
MODEL_LOGISTIC_REGRESSION = "Logistic Regression"

# Small, reproducible hyperparameter search space (validated on the validation
# split only; the test split is never used for tuning).
TFIDF_SEARCH: list[dict] = [
    {"ngram_range": (1, 1), "min_df": 1},
    {"ngram_range": (1, 1), "min_df": 2},
    {"ngram_range": (1, 2), "min_df": 1},
    {"ngram_range": (1, 2), "min_df": 2},
    {"ngram_range": (1, 2), "min_df": 3},
    {"ngram_range": (1, 3), "min_df": 2},
]

MODEL_SEARCH: dict[str, list[dict]] = {
    MODEL_NAIVE_BAYES: [{"alpha": alpha} for alpha in (0.1, 0.5, 1.0)],
    MODEL_LOGISTIC_REGRESSION: [{"C": c} for c in (0.5, 1.0, 3.0)],
}


def make_vectorizer(**overrides) -> TfidfVectorizer:
    """Build a TF-IDF vectorizer from shared defaults plus explicit overrides."""
    settings = {**TFIDF_DEFAULTS, **overrides}
    return TfidfVectorizer(
        lowercase=settings["lowercase"],
        strip_accents=settings["strip_accents"],
        ngram_range=settings["ngram_range"],
        min_df=settings["min_df"],
        max_df=settings["max_df"],
        sublinear_tf=settings["sublinear_tf"],
        dtype=np.float32,
    )


def make_classifier(name: str, **overrides):
    """Instantiate a fresh, unfitted classifier by model name."""
    if name == MODEL_NAIVE_BAYES:
        return MultinomialNB(alpha=overrides.get("alpha", 0.5))
    if name == MODEL_LOGISTIC_REGRESSION:
        return LogisticRegression(
            C=overrides.get("C", 1.0),
            max_iter=2000,
            random_state=RANDOM_STATE,
        )
    raise ValueError(f"Unknown model name: {name!r}")


def build_pipeline(name: str, tfidf_overrides: dict | None = None, clf_overrides: dict | None = None) -> Pipeline:
    """Return a fresh, unfitted pipeline; TF-IDF is fit on each training split only."""
    return Pipeline(
        [
            ("tfidf", make_vectorizer(**(tfidf_overrides or {}))),
            ("classifier", make_classifier(name, **(clf_overrides or {}))),
        ]
    )


def build_models() -> dict[str, Pipeline]:
    """Return the two baseline pipelines with shared defaults (unfitted)."""
    return {
        MODEL_NAIVE_BAYES: build_pipeline(MODEL_NAIVE_BAYES),
        MODEL_LOGISTIC_REGRESSION: build_pipeline(MODEL_LOGISTIC_REGRESSION),
    }


def build_calibrated_pipeline(
    name: str,
    tfidf_overrides: dict | None = None,
    clf_overrides: dict | None = None,
    calibration_method: str = CALIBRATION_METHOD,
    calibration_cv: int = CALIBRATION_CV,
) -> Pipeline:
    """Return a pipeline whose classifier probabilities are calibrated internally.

    TF-IDF stays outside calibration (fitted once on training text); only the
    classifier probabilities are recalibrated with cross-validation.
    """
    classifier = make_classifier(name, **(clf_overrides or {}))
    calibrated = CalibratedClassifierCV(
        estimator=classifier,
        method=calibration_method,
        cv=calibration_cv,
    )
    return Pipeline(
        [
            ("tfidf", make_vectorizer(**(tfidf_overrides or {}))),
            ("classifier", calibrated),
        ]
    )
