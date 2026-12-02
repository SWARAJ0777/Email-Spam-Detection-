"""Shared inference, input validation, and model artifact helpers.

Input handling guarantees (security):
  * subject/body must be strings; control characters are stripped;
  * empty / whitespace-only input is rejected;
  * inputs are length-limited (subject + total message);
  * user content is never rendered as HTML, executed, persisted, or logged;
  * output contains only a label, probability estimates, and a stable
    confidence band -- never raw echo of user input.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline

from spam_detection.config import (
    DEFAULT_THRESHOLD,
    MAX_MESSAGE_CHARS,
    MAX_SUBJECT_CHARS,
    POSITIVE_LABEL,
    NEGATIVE_LABEL,
    confidence_band,
    model_path,
)
from spam_detection.data import normalize_text, sanitize_input

__all__ = [
    "EmailPrediction",
    "compose_message",
    "predict_message",
    "save_model",
    "load_model",
    "load_model_meta",
    "model_info",
]


@dataclass(frozen=True)
class EmailPrediction:
    """Result of classifying one email.

    ``spam_probability`` / ``ham_probability`` are model *estimates* from the
    (optionally calibrated) classifier; they are not a guarantee that an email
    is malicious or safe. ``confidence`` is the estimate assigned to the chosen
    label; ``confidence_band`` is a readable bucket, not a correctness claim.
    """

    label: str
    spam_probability: float
    threshold: float
    ham_probability: float = 0.0
    confidence: float = 0.0
    confidence_band: str = "Weak"
    calibrated: bool = False

    @property
    def is_spam(self) -> bool:
        return self.label == POSITIVE_LABEL


def _validate_threshold(threshold: object) -> float:
    if isinstance(threshold, bool):
        raise ValueError("Threshold must be a finite number between 0 and 1.")
    try:
        value = float(threshold)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError("Threshold must be a finite number between 0 and 1.") from exc
    if not math.isfinite(value):
        raise ValueError("Threshold must be a finite number between 0 and 1.")
    if not 0.0 <= value <= 1.0:
        raise ValueError("Threshold must be between 0 and 1.")
    return value


def compose_message(subject: str, body: str) -> str:
    """Create the same subject-plus-body representation used for corpus emails."""
    if not isinstance(subject, str) or not isinstance(body, str):
        raise TypeError("Subject and body must both be strings.")
    if len(subject) > MAX_SUBJECT_CHARS:
        raise ValueError(f"Subject must be {MAX_SUBJECT_CHARS:,} characters or fewer.")
    if len(body) > MAX_MESSAGE_CHARS:
        raise ValueError(f"Email body must be {MAX_MESSAGE_CHARS:,} characters or fewer.")
    subject = sanitize_input(subject)
    body = sanitize_input(body)
    if not subject.strip() and not body.strip():
        raise ValueError("Enter an email subject or message body.")
    message = f"Subject: {subject}\n\n{body}" if subject.strip() else body
    return normalize_text(message)


def predict_message(model: Pipeline, text: str, threshold: float | None = None) -> EmailPrediction:
    """Validate input and return a spam decision plus probability estimates.

    ``threshold`` defaults to the artifact's recommended ``spam_threshold_``
    (chosen on the validation split during training), falling back to 0.5.
    """
    if not isinstance(text, str):
        raise TypeError("Email text must be a string.")
    if len(text) > MAX_MESSAGE_CHARS + MAX_SUBJECT_CHARS + 64:
        # Cheap pre-check before normalization work on very large inputs.
        raise ValueError(f"Email text must be {MAX_MESSAGE_CHARS:,} characters or fewer.")

    if threshold is None:
        threshold = getattr(model, "spam_threshold_", DEFAULT_THRESHOLD)
    threshold_value = _validate_threshold(threshold)

    message = normalize_text(sanitize_input(text))
    if not message:
        raise ValueError("Enter an email subject or message body.")
    if len(message) > MAX_MESSAGE_CHARS:
        raise ValueError(f"Email text must be {MAX_MESSAGE_CHARS:,} characters or fewer.")

    vectorizer = model.named_steps.get("tfidf")
    if vectorizer is None:
        raise ValueError("The loaded model is missing its TF-IDF text preprocessing step.")
    if vectorizer.transform([message]).nnz == 0:
        raise ValueError("No usable word tokens were found. Add more readable email text.")

    classes = list(model.classes_)
    if POSITIVE_LABEL not in classes or not hasattr(model, "predict_proba"):
        raise ValueError("The loaded model must expose ham/spam probability estimates.")
    spam_index = classes.index(POSITIVE_LABEL)
    ham_index = classes.index(NEGATIVE_LABEL) if NEGATIVE_LABEL in classes else 1 - spam_index

    proba = model.predict_proba([message])[0]
    spam_probability = _clamp_unit(float(proba[spam_index]))
    ham_probability = _clamp_unit(float(proba[ham_index]))

    is_spam = spam_probability >= threshold_value
    label = POSITIVE_LABEL if is_spam else NEGATIVE_LABEL
    confidence = spam_probability if is_spam else ham_probability
    return EmailPrediction(
        label=label,
        spam_probability=spam_probability,
        threshold=threshold_value,
        ham_probability=ham_probability,
        confidence=confidence,
        confidence_band=confidence_band(confidence),
        calibrated=bool(getattr(model, "is_calibrated_", False)),
    )


def _clamp_unit(value: float) -> float:
    """Guard against tiny floating-point overshoot outside [0, 1]."""
    if not math.isfinite(value):
        return 0.0
    return min(1.0, max(0.0, value))


def save_model(model: Pipeline, path: Path | None = None, meta: dict | None = None) -> Path:
    """Persist a fitted scikit-learn pipeline for the app (atomic write)."""
    target = Path(path) if path is not None else model_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = target.with_name(f"{target.name}.tmp")
    joblib.dump(model, temporary_path)
    temporary_path.replace(target)
    if meta is not None:
        meta_path = target.with_name(f"{target.stem}.meta.json")
        temp_tmp = meta_path.with_name(f"{meta_path.name}.tmp")
        with temp_tmp.open("w", encoding="utf-8") as output:
            json.dump(meta, output, indent=2, allow_nan=False)
            output.write("\n")
        temp_tmp.replace(meta_path)
    return target


def load_model(path: Path | None = None) -> Pipeline:
    """Load a model artifact produced by this project.

    SECURITY: joblib uses Python object serialization. Only load artifacts
    created by this project from a trusted location; never load an untrusted
    model file. See README "Security".
    """
    target = Path(path) if path is not None else model_path()
    if not target.is_file():
        raise FileNotFoundError(f"Model not found at {target}. Run `python train.py` first.")
    try:
        model = joblib.load(target)
    except Exception as exc:
        raise ValueError(f"Could not load model artifact at {target}; rerun `python train.py`.") from exc
    if not isinstance(model, Pipeline):
        raise ValueError("Model artifact is not a scikit-learn Pipeline.")
    if "tfidf" not in model.named_steps:
        raise ValueError("Model artifact does not contain the expected TF-IDF step.")
    return model


def load_model_meta(path: Path | None = None) -> dict:
    """Load sidecar model metadata if present, else an empty dict."""
    target = Path(path) if path is not None else model_path()
    meta_path = target.with_name(f"{target.stem}.meta.json")
    if not meta_path.is_file():
        return {}
    try:
        with meta_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def model_info(model: Pipeline, meta: dict | None = None) -> dict:
    """Small, safe summary for display (no secrets, no user data)."""
    meta = meta or {}
    classifier = model.named_steps.get("classifier")
    classifier_name = type(classifier).__name__
    if classifier_name == "CalibratedClassifierCV":
        inner = getattr(classifier, "estimator", None)
        classifier_name = f"CalibratedClassifierCV({type(inner).__name__})"
    return {
        "classifier": classifier_name,
        "selected_model": meta.get("selected_model", getattr(model, "model_name_", "unknown")),
        "calibrated": bool(getattr(model, "is_calibrated_", False)),
        "calibration_method": meta.get("calibration_method"),
        "spam_threshold": float(getattr(model, "spam_threshold_", DEFAULT_THRESHOLD)),
        "version": meta.get("version"),
        "trained_utc": meta.get("trained_utc"),
        "n_features": meta.get("n_features"),
    }
