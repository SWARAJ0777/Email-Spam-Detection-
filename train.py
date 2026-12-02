"""Stratified train/validation/test model comparison, tuning, and evaluation.

Methodology (no test-set leakage):
  1. Stratified 70/15/15 split with a fixed random seed; exact duplicates are
     removed beforehand so copies cannot land in different partitions.
  2. A small, reproducible hyperparameter search per model family is scored on
     the VALIDATION split only. Selection metric: spam F1, tie-broken by lower
     ham false-positive rate (fewer genuine emails flagged as spam), then spam
     recall. Accuracy is reported but does not select.
  3. Probability calibration (scikit-learn ``CalibratedClassifierCV``,
     sigmoid) is applied only if it lowers validation Brier score vs. the plain
     model. Choice is made on validation, never test.
  4. A conservative spam DECISION THRESHOLD is chosen on validation scores:
     maximise spam F1, tie-break lower ham false-positive rate, then spam
     recall; clamped to a safe range. This reduces false positives on genuine
     mail compared with a blind 0.5 cutoff.
  5. The chosen pipeline is refit on train + validation; the test split is
     touched exactly once for final, honest reporting. No metric is fabricated.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from spam_detection.config import (
    CALIBRATION_CV,
    CALIBRATION_METHOD,
    CLASS_ORDER,
    CONFUSION_MATRIX_PATH,
    DATASET_ARCHIVES,
    DATASET_BASE_URL,
    DEFAULT_THRESHOLD,
    EVALUATION_PATH,
    FRONTEND_EVALUATION_PATH,
    MAX_THRESHOLD,
    MIN_THRESHOLD,
    MODEL_PATH,
    POSITIVE_LABEL,
    NEGATIVE_LABEL,
    RANDOM_STATE,
    TEST_FRACTION,
    VALIDATION_FRACTION,
)
from spam_detection.data import clean_dataset, dataset_audit, load_raw_dataset
from spam_detection.features import (
    MODEL_LOGISTIC_REGRESSION,
    MODEL_NAIVE_BAYES,
    MODEL_SEARCH,
    TFIDF_SEARCH,
    build_calibrated_pipeline,
    build_pipeline,
)
from spam_detection.predict import save_model

# Package version is recorded in model metadata.
from spam_detection import __version__


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
def split_dataset(data: pd.DataFrame) -> tuple[pd.Series, ...]:
    """Create stratified 70/15/15 train, validation, and test partitions."""
    if not {"text", "label"}.issubset(data.columns):
        raise ValueError("Cleaned dataset must contain 'text' and 'label' columns.")
    counts = data["label"].value_counts()
    if any(counts.get(label, 0) < 4 for label in CLASS_ORDER):
        raise ValueError("At least four unique emails per class are required for stratified splitting.")

    texts = data["text"]
    labels = data["label"]
    holdout_fraction = TEST_FRACTION + VALIDATION_FRACTION
    try:
        x_train, x_holdout, y_train, y_holdout = train_test_split(
            texts,
            labels,
            test_size=holdout_fraction,
            random_state=RANDOM_STATE,
            stratify=labels,
        )
        test_share_of_holdout = TEST_FRACTION / holdout_fraction
        x_validation, x_test, y_validation, y_test = train_test_split(
            x_holdout,
            y_holdout,
            test_size=test_share_of_holdout,
            random_state=RANDOM_STATE,
            stratify=y_holdout,
        )
    except ValueError as exc:
        raise ValueError(f"Could not create stratified 70/15/15 splits: {exc}") from exc

    return x_train, x_validation, x_test, y_train, y_validation, y_test


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def _spam_index(model: Pipeline) -> int:
    classes = list(model.classes_)
    return classes.index(POSITIVE_LABEL)


def spam_scores(model: Pipeline, texts: pd.Series) -> np.ndarray:
    """Calibrated/uncalibrated spam probability estimates for each message."""
    probabilities = model.predict_proba(texts)
    return probabilities[:, _spam_index(model)].astype(float)


def _metrics_from_predictions(labels: pd.Series, predictions: np.ndarray) -> dict[str, Any]:
    y_true = labels.to_numpy()
    report = classification_report(
        y_true,
        predictions,
        labels=list(CLASS_ORDER),
        target_names=list(CLASS_ORDER),
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, predictions, labels=list(CLASS_ORDER))
    tn, fp, fn, tp = (int(matrix[0, 0]), int(matrix[0, 1]), int(matrix[1, 0]), int(matrix[1, 1]))
    actual_ham = tn + fp
    actual_spam = fn + tp
    ham_precision = float(precision_score(y_true, predictions, pos_label=NEGATIVE_LABEL, zero_division=0))
    ham_recall = float(recall_score(y_true, predictions, pos_label=NEGATIVE_LABEL, zero_division=0))
    return {
        "metrics": {
            "accuracy": float(accuracy_score(y_true, predictions)),
            "macro_f1": float(f1_score(y_true, predictions, average="macro", labels=list(CLASS_ORDER), zero_division=0)),
            "spam_precision": float(precision_score(y_true, predictions, pos_label=POSITIVE_LABEL, zero_division=0)),
            "spam_recall": float(recall_score(y_true, predictions, pos_label=POSITIVE_LABEL, zero_division=0)),
            "spam_f1": float(report[POSITIVE_LABEL]["f1-score"]),
            "ham_precision": ham_precision,
            "ham_recall": ham_recall,
            # False-positive rate: share of genuine (ham) mail flagged as spam.
            "false_positive_rate": float(fp / actual_ham) if actual_ham else 0.0,
            # False-negative rate: share of spam missed.
            "false_negative_rate": float(fn / actual_spam) if actual_spam else 0.0,
        },
        "classification_report": report,
        "confusion_matrix": {
            "labels": list(CLASS_ORDER),
            "values": [[tn, fp], [fn, tp]],
        },
    }


def _evaluate(model: Pipeline, texts: pd.Series, labels: pd.Series, threshold: float = DEFAULT_THRESHOLD) -> dict[str, Any]:
    scores = spam_scores(model, texts)
    predictions = np.where(scores >= threshold, POSITIVE_LABEL, NEGATIVE_LABEL)
    return _metrics_from_predictions(labels, predictions)


def selection_key(metrics: dict[str, Any]) -> tuple[float, ...]:
    """Rank candidates: spam F1, then fewer genuine-mail false positives, then recall.

    Lower false-positive rate is preferred because genuine emails should not be
    incorrectly flagged as spam. Accuracy is intentionally not the criterion.
    """
    return (
        float(metrics["spam_f1"]),
        -float(metrics["false_positive_rate"]),
        float(metrics["spam_recall"]),
        float(metrics["ham_precision"]),
        float(metrics["accuracy"]),
    )


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
def _brier(y_true: pd.Series, scores: np.ndarray) -> float:
    y_binary = (y_true.to_numpy() == POSITIVE_LABEL).astype(int)
    return float(brier_score_loss(y_binary, scores))


def calibration_summary(y_true: pd.Series, scores: np.ndarray, n_bins: int = 5) -> dict[str, Any]:
    """Brier score + a small reliability table (honest calibration check)."""
    y_binary = (y_true.to_numpy() == POSITIVE_LABEL).astype(int).astype(float)
    scores = np.clip(scores, 0.0, 1.0)
    bins: list[dict[str, Any]] = []
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for index in range(n_bins):
        low, high = edges[index], edges[index + 1]
        if index == n_bins - 1:
            mask = (scores >= low) & (scores <= high)
        else:
            mask = (scores >= low) & (scores < high)
        count = int(mask.sum())
        bins.append(
            {
                "bin_low": float(low),
                "bin_high": float(high),
                "count": count,
                "mean_predicted_spam": float(scores[mask].mean()) if count else None,
                "observed_spam_rate": float(y_binary[mask].mean()) if count else None,
            }
        )
    return {"brier_score": _brier(y_true, scores), "n_bins": n_bins, "bins": bins}


# --------------------------------------------------------------------------- #
# Threshold selection (validation only; reduces genuine-mail false positives)
# --------------------------------------------------------------------------- #
def choose_threshold(y_true: pd.Series, scores: np.ndarray) -> tuple[float, dict[str, Any]]:
    """Pick a spam decision threshold on validation scores.

    Objective: maximise spam F1; tie-break lower ham false-positive rate, then
    higher spam recall, then higher ham precision, then higher threshold
    (more conservative toward genuine mail). Clamped to [MIN_THRESHOLD,
    MAX_THRESHOLD]. Returns the threshold plus its validation metrics.
    """
    y_true = y_true.reset_index(drop=True)
    scores = np.clip(np.asarray(scores, dtype=float), 0.0, 1.0)

    unique = sorted(set(float(value) for value in scores))
    candidates = {DEFAULT_THRESHOLD, MIN_THRESHOLD, MAX_THRESHOLD}
    candidates.update(unique)
    for low, high in zip(unique, unique[1:]):
        candidates.add((low + high) / 2.0)
    candidates = {min(MAX_THRESHOLD, max(MIN_THRESHOLD, value)) for value in candidates}
    candidates = sorted(candidates)

    best_key: tuple[float, ...] | None = None
    best_threshold = DEFAULT_THRESHOLD
    best_metrics: dict[str, Any] = {}
    for threshold in candidates:
        predictions = np.where(scores >= threshold, POSITIVE_LABEL, NEGATIVE_LABEL)
        metrics = _metrics_from_predictions(y_true, predictions)["metrics"]
        key = (
            metrics["spam_f1"],
            -metrics["false_positive_rate"],
            metrics["spam_recall"],
            metrics["ham_precision"],
            metrics["accuracy"],
            threshold,  # prefer more conservative on full ties
        )
        if best_key is None or key > best_key:
            best_key = key
            best_threshold = threshold
            best_metrics = metrics

    return float(best_threshold), best_metrics


# --------------------------------------------------------------------------- #
# Hyperparameter search
# --------------------------------------------------------------------------- #
def _search_model(
    name: str,
    x_train: pd.Series,
    y_train: pd.Series,
    x_validation: pd.Series,
    y_validation: pd.Series,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Grid-search TF-IDF + classifier hyperparameters on validation only."""
    records: list[dict[str, Any]] = []
    best_key: tuple[float, ...] | None = None
    best_config: dict[str, Any] = {}

    for tfidf_overrides in TFIDF_SEARCH:
        for clf_overrides in MODEL_SEARCH[name]:
            pipeline = build_pipeline(name, tfidf_overrides, clf_overrides)
            pipeline.fit(x_train, y_train)
            metrics = _evaluate(pipeline, x_validation, y_validation, threshold=DEFAULT_THRESHOLD)["metrics"]
            record = {
                "model": name,
                "tfidf_overrides": _jsonable(tfidf_overrides),
                "classifier_overrides": _jsonable(clf_overrides),
                "validation_metrics": metrics,
                "selection_key": list(selection_key(metrics)),
            }
            records.append(record)
            key = selection_key(metrics)
            if best_key is None or key > best_key:
                best_key = key
                best_config = {"tfidf_overrides": tfidf_overrides, "clf_overrides": clf_overrides, "metrics": metrics}

    return best_config, records


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


# --------------------------------------------------------------------------- #
# IO
# --------------------------------------------------------------------------- #
def _write_json(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    temporary_path.replace(path)


def _save_confusion_matrix(result: dict[str, Any], path: Path) -> None:
    matrix = result["confusion_matrix"]["values"]
    labels = result["confusion_matrix"]["labels"]
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(6.2, 4.8))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="YlGnBu",
        cbar=False,
        xticklabels=labels,
        yticklabels=labels,
        linewidths=0.5,
        linecolor="#ffffff",
        ax=axis,
    )
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("Actual label")
    axis.set_title("Final test set confusion matrix")
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


# --------------------------------------------------------------------------- #
# Main workflow
# --------------------------------------------------------------------------- #
def train_and_evaluate() -> dict[str, Any]:
    """Run the complete project workflow and return its measured report."""
    raw_data = load_raw_dataset(download_if_missing=True)
    cleaned_data = clean_dataset(raw_data)
    if cleaned_data.empty:
        raise ValueError("No usable email messages remain after data cleaning.")
    audit = dataset_audit(raw_data, cleaned_data)

    x_train, x_validation, x_test, y_train, y_validation, y_test = split_dataset(cleaned_data)

    # ---- Phase 1: per-family hyperparameter search on validation ------------ #
    search_results: dict[str, list[dict[str, Any]]] = {}
    best_per_model: dict[str, dict[str, Any]] = {}
    for name in (MODEL_NAIVE_BAYES, MODEL_LOGISTIC_REGRESSION):
        best_config, records = _search_model(name, x_train, y_train, x_validation, y_validation)
        search_results[name] = records
        best_per_model[name] = best_config

    selected_name = max(best_per_model, key=lambda name: selection_key(best_per_model[name]["metrics"]))
    chosen = best_per_model[selected_name]
    tfidf_overrides = chosen["tfidf_overrides"]
    clf_overrides = chosen["clf_overrides"]

    # `validation_comparison` keeps back-compatible best-metrics-per-model view.
    validation_comparison: dict[str, dict[str, float]] = {
        name: {key: float(value) for key, value in config["metrics"].items()}
        for name, config in best_per_model.items()
    }

    # ---- Phase 2: choose probability calibration on validation ------------- #
    plain_model = build_pipeline(selected_name, tfidf_overrides, clf_overrides)
    plain_model.fit(x_train, y_train)
    brier_plain = _brier(y_validation, spam_scores(plain_model, x_validation))

    calibration_model = build_calibrated_pipeline(
        selected_name,
        tfidf_overrides,
        clf_overrides,
        calibration_method=CALIBRATION_METHOD,
        calibration_cv=CALIBRATION_CV,
    )
    calibration_model.fit(x_train, y_train)
    brier_calibrated = _brier(y_validation, spam_scores(calibration_model, x_validation))

    use_calibration = bool(brier_calibrated <= brier_plain)
    threshold_source = calibration_model if use_calibration else plain_model

    # ---- Phase 3: choose spam decision threshold on validation ------------- #
    validation_scores = spam_scores(threshold_source, x_validation)
    threshold, threshold_validation_metrics = choose_threshold(y_validation, validation_scores)

    # ---- Phase 4: refit chosen pipeline on train + validation -------------- #
    x_train_validation = pd.concat([x_train, x_validation], ignore_index=True)
    y_train_validation = pd.concat([y_train, y_validation], ignore_index=True)

    if use_calibration:
        final_model = build_calibrated_pipeline(
            selected_name,
            tfidf_overrides,
            clf_overrides,
            calibration_method=CALIBRATION_METHOD,
            calibration_cv=CALIBRATION_CV,
        )
    else:
        final_model = build_pipeline(selected_name, tfidf_overrides, clf_overrides)
    final_model.fit(x_train_validation, y_train_validation)

    # Persist decision + provenance on the artifact itself (not secrets).
    final_model.spam_threshold_ = float(threshold)
    final_model.is_calibrated_ = bool(use_calibration)
    final_model.model_name_ = selected_name

    # ---- Phase 5: honest single evaluation on untouched test split --------- #
    test_scores = spam_scores(final_model, x_test)
    test_result = _metrics_from_predictions(
        y_test,
        np.where(test_scores >= threshold, POSITIVE_LABEL, NEGATIVE_LABEL),
    )
    test_default = _evaluate(final_model, x_test, y_test, threshold=DEFAULT_THRESHOLD)
    test_calibration = calibration_summary(y_test, test_scores)

    vocabulary_size = int(len(final_model.named_steps["tfidf"].vocabulary_))

    trained_utc = datetime.now(timezone.utc).isoformat()
    meta = {
        "version": __version__,
        "selected_model": selected_name,
        "calibration_method": CALIBRATION_METHOD if use_calibration else None,
        "calibrated": use_calibration,
        "spam_threshold": float(threshold),
        "trained_utc": trained_utc,
        "n_features": vocabulary_size,
        "tfidf_overrides": _jsonable(tfidf_overrides),
        "classifier_overrides": _jsonable(clf_overrides),
        "final_fit_rows": int(len(x_train_validation)),
        "random_state": RANDOM_STATE,
    }
    save_model(final_model, MODEL_PATH, meta=meta)

    report: dict[str, Any] = {
        "generated_utc": trained_utc,
        "model_version": __version__,
        "dataset": {
            "name": "Apache SpamAssassin Public Mail Corpus",
            "source": f"{DATASET_BASE_URL}readme.html",
            "archives": list(DATASET_ARCHIVES.values()),
            **audit,
        },
        "split": {
            "random_state": RANDOM_STATE,
            "train_rows": int(len(x_train)),
            "validation_rows": int(len(x_validation)),
            "test_rows": int(len(x_test)),
            "final_fit_rows": int(len(x_train_validation)),
            "strategy": "stratified 70/15/15 train/validation/test",
            "duplicates_removed_before_split": True,
        },
        "selection": {
            "selected_model": selected_name,
            "metric": "validation spam F1",
            "tie_breakers": ["lower ham false-positive rate", "validation spam recall", "validation ham precision", "validation accuracy"],
            "test_split_used_for_selection": False,
            "chosen_tfidf_overrides": _jsonable(tfidf_overrides),
            "chosen_classifier_overrides": _jsonable(clf_overrides),
        },
        "hyperparameter_search": {
            "space": {"tfidf": _jsonable(TFIDF_SEARCH), "classifier": _jsonable(MODEL_SEARCH)},
            "results": search_results,
        },
        "validation_comparison": validation_comparison,
        "calibration": {
            "applied": use_calibration,
            "method": CALIBRATION_METHOD if use_calibration else None,
            "cv": CALIBRATION_CV,
            "validation_brier_uncalibrated": brier_plain,
            "validation_brier_calibrated": brier_calibrated,
            "choice_rule": "apply calibration iff validation Brier score does not worsen",
            "test_calibration": test_calibration,
            "note": "Probability estimates are calibrated to historical data; they are not a guarantee for any individual email.",
        },
        "threshold": {
            "value": float(threshold),
            "default_for_reference": DEFAULT_THRESHOLD,
            "bounds": [MIN_THRESHOLD, MAX_THRESHOLD],
            "selected_on": "validation",
            "rule": "maximise spam F1; tie-break lower ham false-positive rate, then spam recall, then ham precision, then higher threshold",
            "validation_metrics_at_threshold": threshold_validation_metrics,
            "note": "Lowering the threshold flags more spam but can raise false positives on genuine mail; adjustable in the UI.",
        },
        "test": {
            "model": selected_name,
            "threshold": float(threshold),
            **test_result,
        },
        "test_at_default_threshold_0_5": {
            "model": selected_name,
            "threshold": DEFAULT_THRESHOLD,
            **test_default,
        },
        "preprocessing": {
            "vectorizer": "TfidfVectorizer",
            "shared_defaults": _jsonable(_tfidf_defaults_view()),
            "overrides": _jsonable(tfidf_overrides),
            "ngram_range": list(tfidf_overrides.get("ngram_range", _tfidf_defaults_view()["ngram_range"])),
            "min_df": tfidf_overrides.get("min_df", _tfidf_defaults_view()["min_df"]),
            "max_df": _tfidf_defaults_view()["max_df"],
            "sublinear_tf": _tfidf_defaults_view()["sublinear_tf"],
            "vocabulary_size": vocabulary_size,
            "steps_fitted_on": "training partition only during comparison; train plus validation after model selection",
            "normalization": "Unicode NFKC + whitespace collapse; lowercase + accent strip in vectorizer",
        },
    }
    _write_json(report, EVALUATION_PATH)
    _write_json(report, FRONTEND_EVALUATION_PATH)
    _save_confusion_matrix(test_result, CONFUSION_MATRIX_PATH)
    return report


def _tfidf_defaults_view() -> dict[str, Any]:
    from spam_detection.config import TFIDF_DEFAULTS

    return {key: _jsonable(value) for key, value in TFIDF_DEFAULTS.items()}


def main() -> None:
    report = train_and_evaluate()
    test_metrics = report["test"]["metrics"]
    print(f"Selected on validation: {report['selection']['selected_model']}")
    print(f"Probability calibration applied: {report['calibration']['applied']}")
    print(f"Chosen spam threshold (validation): {report['threshold']['value']:.4f}")
    print("Final held-out test metrics (at chosen threshold):")
    for name, value in test_metrics.items():
        print(f"  {name}: {value:.4f}")
    print(f"Test Brier score: {report['calibration']['test_calibration']['brier_score']:.4f}")
    print(f"Full report: {EVALUATION_PATH}")
    print(f"Saved model: {MODEL_PATH}")


if __name__ == "__main__":
    main()
