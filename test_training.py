import numpy as np
import pandas as pd
import pytest

from spam_detection.data import clean_dataset, dataset_audit
from spam_detection.features import build_calibrated_pipeline
from spam_detection.predict import model_info, predict_message, save_model, load_model, load_model_meta
from spam_detection.train import (
    calibration_summary,
    choose_threshold,
    selection_key,
)


def test_choose_threshold_separates_clear_classes_without_false_positives():
    labels = pd.Series(["ham"] * 10 + ["spam"] * 5)
    scores = np.array([0.05] * 10 + [0.95] * 5)

    threshold, metrics = choose_threshold(labels, scores)

    assert 0.05 <= threshold <= 0.95
    assert metrics["spam_f1"] == pytest.approx(1.0)
    assert metrics["false_positive_rate"] == pytest.approx(0.0)
    assert metrics["spam_recall"] == pytest.approx(1.0)


def test_choose_threshold_avoids_flagging_genuine_mail():
    labels = pd.Series(["ham", "ham", "spam", "spam"])
    scores = np.array([0.40, 0.40, 0.90, 0.90])

    _threshold, metrics = choose_threshold(labels, scores)

    assert metrics["false_positive_rate"] == pytest.approx(0.0)
    assert metrics["spam_recall"] == pytest.approx(1.0)


def test_selection_prefers_lower_false_positive_rate_on_equal_f1():
    better = {
        "spam_f1": 0.9,
        "false_positive_rate": 0.0,
        "spam_recall": 0.9,
        "ham_precision": 1.0,
        "accuracy": 0.95,
    }
    worse = {**better, "false_positive_rate": 0.05}

    assert selection_key(better) > selection_key(worse)


def test_calibration_summary_is_bounded_and_counts_every_row():
    labels = pd.Series(["ham", "ham", "spam", "spam"])
    scores = np.array([0.1, 0.2, 0.8, 0.9])

    summary = calibration_summary(labels, scores, n_bins=5)

    assert 0.0 <= summary["brier_score"] <= 1.0
    assert sum(bucket["count"] for bucket in summary["bins"]) == len(scores)


def test_dataset_audit_reports_removed_rows():
    raw = pd.DataFrame(
        {
            "text": ["A useful email", "  A useful email  ", "Same message", "Same message", "   ", None, "Unknown target"],
            "label": ["legitimate", "ham", "ham", "spam", "spam", "spam", None],
        }
    )
    cleaned = clean_dataset(raw)
    audit = dataset_audit(raw, cleaned)

    assert audit["clean_rows"] == len(cleaned)
    assert audit["duplicate_text_rows_removed"] >= 1
    assert audit["conflicting_label_texts_removed"] >= 1
    assert audit["empty_text_rows"] >= 1
    assert audit["missing_label_rows"] >= 1
    assert audit["class_counts_after_cleaning"]["ham"] == 1


@pytest.fixture()
def calibrated_pipeline():
    ham = [
        "Subject: project meeting agenda and team notes",
        "Subject: monthly budget review for the project",
        "Subject: planning session schedule and agenda",
        "Subject: team report attached for review",
        "Subject: shared work folder and meeting notes",
        "Subject: quarterly project plan discussion",
        "Subject: meeting room change for the team",
        "Subject: notes from the planning call",
    ] * 2
    spam = [
        "Subject: claim your free cash prize now click the link",
        "Subject: you have won a free offer claim prize",
        "Subject: urgent guaranteed cash reward click here",
        "Subject: winner notice claim free money today",
        "Subject: selected to win prize claim offer now",
        "Subject: free cash rewards click the link immediately",
        "Subject: congratulations winner claim your cash",
        "Subject: urgent prize offer click now to win",
    ] * 2
    model = build_calibrated_pipeline("Logistic Regression", {"min_df": 1}, {"C": 1.0})
    model.fit(ham + spam, ["ham"] * len(ham) + ["spam"] * len(spam))
    return model


def test_calibrated_pipeline_outputs_valid_probability_distribution(calibrated_pipeline):
    probabilities = calibrated_pipeline.predict_proba(["Subject: claim your free prize now"])
    assert probabilities.shape == (1, 2)
    assert probabilities.sum() == pytest.approx(1.0)

    result = predict_message(calibrated_pipeline, "Subject: claim your free prize now")
    assert result.spam_probability + result.ham_probability == pytest.approx(1.0)
    assert result.confidence == (result.spam_probability if result.is_spam else result.ham_probability)
    assert result.confidence_band in {"Strong", "Moderate", "Weak"}


def test_save_model_writes_metadata_and_loads_it(calibrated_pipeline, tmp_path):
    model_path = tmp_path / "pipeline.joblib"
    calibrated_pipeline.spam_threshold_ = 0.62
    save_model(calibrated_pipeline, model_path, meta={"selected_model": "Logistic Regression", "version": "test"})

    reloaded = load_model(model_path)
    meta = load_model_meta(model_path)
    info = model_info(reloaded, meta)

    assert meta["selected_model"] == "Logistic Regression"
    assert info["spam_threshold"] == pytest.approx(0.62)
    # Default threshold comes from the artifact attribute.
    assert predict_message(reloaded, "Subject: a normal project meeting note").threshold == pytest.approx(0.62)
