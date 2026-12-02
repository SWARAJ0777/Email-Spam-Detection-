"""End-to-end smoke test for the Streamlit dashboard.

Uses Streamlit's official AppTest harness to exercise the real app script:
model loading, the Analyse button, the result panel, and Clear/Reset controls.
The tiny fixture model is for exercising code paths only; it is NOT reported as
model performance.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from spam_detection.features import build_models
from spam_detection.predict import save_model

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def _find(elements, key):
    for element in elements:
        if getattr(element, "key", None) == key:
            return element
    raise AssertionError(f"Widget with key {key!r} not found")


@pytest.fixture()
def app(tmp_path, monkeypatch):
    ham = [
        "Subject: project meeting agenda. The team meeting is at noon and the plan is ready.",
        "Subject: monthly project update. Please review the meeting agenda and send comments.",
        "Subject: notes from our team. The project meeting notes are in the shared folder.",
        "Subject: budget review. Please join the meeting to discuss the quarterly plan.",
        "Subject: planning session. Our team will review the project schedule.",
        "Subject: project report. The meeting agenda and report are attached for review.",
    ]
    spam = [
        "Subject: claim your prize. You have won free cash, click the link to claim this offer.",
        "Subject: free cash offer. You were selected to win a prize; claim your money today.",
        "Subject: winner notice. Win cash now and claim this free prize before it expires.",
        "Subject: urgent guaranteed prize. Click here to claim free money and cash rewards now.",
        "Subject: your free offer. Claim the prize and win cash today, click the link immediately.",
        "Subject: congratulations winner. Claim your cash prize now before this free offer ends.",
    ]
    model = build_models()["Logistic Regression"]
    model.fit(ham + spam, ["ham"] * len(ham) + ["spam"] * len(spam))
    model.spam_threshold_ = 0.5
    model.is_calibrated_ = False
    model.model_name_ = "Logistic Regression"

    model_path = tmp_path / "fixture_model.joblib"
    save_model(model, model_path)
    monkeypatch.setenv("SIFTMAIL_MODEL_PATH", str(model_path))

    test = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
    assert not test.exception, test.exception
    return test


def _markdown_text(app):
    return " ".join(str(element.value or "") for element in app.markdown)


def test_app_loads_and_shows_email_inputs_and_controls(app):
    assert len(app.text_area) == 1
    assert len(app.text_input) >= 1
    assert _find(app.button, "analyse_button") is not None
    assert _find(app.button, "clear_button") is not None
    assert _find(app.button, "reset_button") is not None


def test_analyse_spam_message_displays_spam_panel(app):
    app.text_area[0].input("Claim your free cash prize now, click this link immediately")
    _find(app.button, "analyse_button").click()
    app.run()

    assert not app.exception, app.exception
    text = _markdown_text(app)
    assert "SPAM" in text
    assert "Estimated spam probability" in text


def test_analyse_genuine_message_displays_genuine_panel(app):
    app.text_area[0].input("Please review the project meeting agenda and send your notes")
    _find(app.button, "analyse_button").click()
    app.run()

    assert not app.exception, app.exception
    assert "GENUINE (HAM)" in _markdown_text(app)


def test_empty_input_shows_safe_error_and_clear_resets_fields(app):
    _find(app.button, "analyse_button").click()
    app.run()
    assert not app.exception
    assert len(app.error) >= 1

    app.text_area[0].input("A normal project update for the team meeting")
    app.run()
    _find(app.button, "clear_button").click()
    app.run()

    assert app.text_area[0].value == ""
    assert "Estimated spam probability" not in _markdown_text(app)


def test_reset_restores_recommended_threshold(app):
    app.slider[0].set_value(0.15)
    app.run()
    _find(app.button, "reset_button").click()
    app.run()
    assert not app.exception
    # Reset uses the artifact's recommended threshold (0.5 in this fixture).
    assert app.slider[0].value == pytest.approx(0.5)
