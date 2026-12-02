import pandas as pd
import pytest

from spam_detection.config import MAX_MESSAGE_CHARS, MAX_SUBJECT_CHARS
from spam_detection.data import sanitize_input
from spam_detection.features import build_models
from spam_detection.predict import compose_message, load_model, predict_message, save_model


@pytest.fixture()
def fitted_model():
    ham = [
        "Subject: project meeting agenda. The team meeting is at noon and the project plan is ready.",
        "Subject: monthly project update. Please review the meeting agenda and send your comments.",
        "Subject: notes from our team. The project meeting notes are in the shared work folder.",
        "Subject: budget review. Please join the meeting to discuss the quarterly project plan.",
        "Subject: planning session. Our team will review the project schedule and meeting notes.",
        "Subject: project report. The meeting agenda and latest team report are attached for review.",
    ]
    spam = [
        "Subject: claim your prize. You have won free cash, click the link now to claim this offer.",
        "Subject: free cash offer. You were selected to win a prize; claim your money today.",
        "Subject: winner notice. Win cash now and claim this free prize before the offer expires.",
        "Subject: urgent guaranteed prize. Click here to claim free money and cash rewards now.",
        "Subject: your free offer. Claim the prize and win cash today, click the link immediately.",
        "Subject: congratulations winner. Claim your cash prize now before this free offer ends.",
    ]
    model = build_models()["Logistic Regression"]
    model.fit(ham + spam, ["ham"] * len(ham) + ["spam"] * len(spam))
    return model


def test_classifier_handles_spam_and_genuine_messages(fitted_model):
    spam_result = predict_message(fitted_model, "Subject: urgent prize. Claim your free cash offer now")
    ham_result = predict_message(fitted_model, "Subject: project meeting. Please review the team agenda")
    assert spam_result.label == "spam"
    assert ham_result.label == "ham"
    assert 0.0 <= spam_result.spam_probability <= 1.0


def test_empty_unusable_oversized_and_bad_threshold_inputs(fitted_model):
    with pytest.raises(ValueError, match="Enter an email"):
        predict_message(fitted_model, " \n  ")
    with pytest.raises(ValueError, match="No usable word tokens"):
        predict_message(fitted_model, "!!! $$$")
    with pytest.raises(ValueError, match="characters or fewer"):
        predict_message(fitted_model, "word " * (MAX_MESSAGE_CHARS // 5 + 1))
    with pytest.raises(ValueError, match="between 0 and 1"):
        predict_message(fitted_model, "A project meeting", threshold=1.5)
    with pytest.raises(ValueError, match="finite number"):
        predict_message(fitted_model, "A project meeting", threshold="nan")
    with pytest.raises(TypeError, match="must be a string"):
        predict_message(fitted_model, None)
    with pytest.raises(ValueError, match="subject or message body"):
        compose_message(" ", "")


def test_model_save_load_and_prediction_round_trip(fitted_model, tmp_path):
    model_path = tmp_path / "model.joblib"
    save_model(fitted_model, model_path)
    reloaded = load_model(model_path)
    result = predict_message(reloaded, "Subject: claim a free prize and cash today")
    assert result.label == "spam"


def test_missing_model_has_actionable_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Run `python train.py` first"):
        load_model(tmp_path / "missing.joblib")


def test_sanitize_input_strips_control_characters_but_keeps_text():
    assert sanitize_input("a\x00b\x07c\x1f") == "abc"
    assert sanitize_input("line one\nline two\ttab") == "line one\nline two\ttab"


def test_prediction_returns_probability_fields_and_is_not_html(fitted_model):
    # A markup/injection-looking string must be treated as ordinary text.
    result = predict_message(
        fitted_model,
        "Subject: <script>alert('x')</script> urgent free cash prize claim now </script>",
    )
    assert result.label in {"spam", "ham"}
    assert 0.0 <= result.spam_probability <= 1.0
    assert result.spam_probability + result.ham_probability == pytest.approx(1.0)
    assert result.is_spam == (result.label == "spam")


def test_threshold_defaults_to_artifact_choice(fitted_model):
    fitted_model.spam_threshold_ = 0.83
    result = predict_message(fitted_model, "Subject: claim your free cash prize now")
    assert result.threshold == pytest.approx(0.83)
    assert predict_message(fitted_model, "Subject: claim your free cash prize now", threshold=0.2).threshold == pytest.approx(0.2)


def test_rejects_boolean_and_empty_thresholds(fitted_model):
    with pytest.raises(ValueError, match="finite number"):
        predict_message(fitted_model, "A project meeting", threshold=True)
    with pytest.raises(ValueError, match="finite number"):
        predict_message(fitted_model, "A project meeting", threshold="")


def test_compose_message_enforces_limits_and_rejects_non_strings():
    with pytest.raises(ValueError, match="Subject must be"):
        compose_message("x" * (MAX_SUBJECT_CHARS + 1), "body")
    with pytest.raises(ValueError, match="Email body must be"):
        compose_message("subject", "x" * (MAX_MESSAGE_CHARS + 1))
    with pytest.raises(TypeError, match="must both be strings"):
        compose_message("subject", 123)  # type: ignore[arg-type]