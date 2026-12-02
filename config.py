"""Shared paths and reproducible project settings.

No secrets live here. Paths are derived from the project root so the project
works regardless of the current working directory. A small set of environment
overrides is provided for deployment (e.g. pointing at a read-only model
artifact); nothing sensitive is read from the environment.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
MODEL_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

MODEL_PATH = MODEL_DIR / "email_spam_pipeline.joblib"
MODEL_META_PATH = MODEL_DIR / "email_spam_pipeline.meta.json"
EVALUATION_PATH = REPORTS_DIR / "evaluation.json"
CONFUSION_MATRIX_PATH = REPORTS_DIR / "confusion_matrix.png"
FRONTEND_EVALUATION_PATH = PROJECT_ROOT / "public" / "evaluation.json"

DATASET_BASE_URL = "https://spamassassin.apache.org/old/publiccorpus/"
DATASET_ARCHIVES = {
    "ham": "20030228_easy_ham.tar.bz2",
    "spam": "20030228_spam.tar.bz2",
}

RANDOM_STATE = 42
TEST_FRACTION = 0.15
VALIDATION_FRACTION = 0.15
MAX_MESSAGE_CHARS = 100_000
MAX_SUBJECT_CHARS = 500
CLASS_ORDER = ("ham", "spam")
POSITIVE_LABEL = "spam"
NEGATIVE_LABEL = "ham"

# Default decision threshold; overridden per-artifact by `spam_threshold_`.
DEFAULT_THRESHOLD = 0.5
# Conservative bounds for the user-adjustable threshold slider.
MIN_THRESHOLD = 0.05
MAX_THRESHOLD = 0.95

# Probability calibration for the final artifact (scikit-learn CalibratedClassifierCV).
CALIBRATION_METHOD = "sigmoid"
CALIBRATION_CV = 3

# Scikit-learn TF-IDF defaults shared by training and inference.
TFIDF_DEFAULTS = {
    "lowercase": True,
    "strip_accents": "unicode",
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_df": 0.98,
    "sublinear_tf": True,
}

# Human-readable confidence bands (documented in the UI; not a guarantee).
CONFIDENCE_BANDS = (
    (0.75, "Strong"),
    (0.55, "Moderate"),
    (0.0, "Weak"),
)


def model_path() -> Path:
    """Resolve the model artifact path, honouring a safe read-only override."""
    override = os.environ.get("SIFTMAIL_MODEL_PATH")
    return Path(override).expanduser().resolve() if override else MODEL_PATH


def confidence_band(probability_of_verdict: float) -> str:
    """Map the probability assigned to the predicted class to a readable band."""
    for lower_bound, label in CONFIDENCE_BANDS:
        if probability_of_verdict >= lower_bound:
            return label
    return "Weak"
