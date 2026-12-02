"""Interactive Streamlit dashboard for the trained email spam model.

Security notes:
  * User input is validated and sanitised (see spam_detection.predict) and is
    NEVER rendered as raw HTML, never executed, never written to disk, and
    never logged. Custom HTML used for styling contains only fixed strings and
    numeric outputs (with html.escape applied defensively).
  * No secrets/keys are required. The only model loaded is the trusted artifact
    produced by `python train.py` in this project (joblib is unsafe on untrusted
    files -- see README).
  * Errors are shown as safe, generic messages; internals are not exposed.

Privacy note: pasted email is processed in-memory for one prediction and then
discarded. Nothing about your email is stored.
"""

from __future__ import annotations

import html
import json
import os
from pathlib import Path

import streamlit as st

from spam_detection import __version__
from spam_detection.config import (
    EVALUATION_PATH,
    MAX_MESSAGE_CHARS,
    MAX_SUBJECT_CHARS,
    MAX_THRESHOLD,
    MIN_THRESHOLD,
    MODEL_PATH,
)
from spam_detection.predict import (
    compose_message,
    load_model,
    load_model_meta,
    model_info,
    predict_message,
)

APP_NAME = "SiftMail"
APP_TAGLINE = "A closer look at your email"

# --------------------------------------------------------------------------- #
# Styling: light, clean, responsive. Only ever applied to fixed markup.
# --------------------------------------------------------------------------- #
CUSTOM_CSS = """
<style>
:root {
    --sm-paper: #f5f7f6;
    --sm-card: #ffffff;
    --sm-ink: #14201c;
    --sm-muted: #5a6b63;
    --sm-line: #e2e8e4;
    --sm-accent: #1f7a5c;
    --sm-accent-soft: #e8f4ee;
    --sm-ham: #1f7a5c;
    --sm-ham-soft: #e7f4ed;
    --sm-spam: #c23b3b;
    --sm-spam-soft: #fdecec;
    --sm-shadow: 0 1px 2px rgba(16,24,20,.05), 0 10px 30px rgba(16,24,20,.06);
    --sm-radius: 16px;
}
html, body, [class*="css"] { font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif; }
.stApp { background: var(--sm-paper); color: var(--sm-ink); }
.block-container { max-width: 960px; padding-top: 2.2rem; padding-bottom: 4rem; }
section[data-testid="stSidebar"] { background: var(--sm-card); border-right: 1px solid var(--sm-line); }

/* Headings */
.sm-hero { margin-bottom: 1.2rem; }
.sm-eyebrow { color: var(--sm-accent); font-weight: 700; font-size: .78rem; letter-spacing: .08em; text-transform: uppercase; }
.sm-title { font-size: clamp(1.8rem, 4vw, 2.4rem); font-weight: 800; letter-spacing: -.02em; margin: .2rem 0 .3rem; color: var(--sm-ink); }
.sm-subtitle { color: var(--sm-muted); font-size: 1.02rem; margin: 0; max-width: 62ch; }

/* Cards */
.sm-card { background: var(--sm-card); border: 1px solid var(--sm-line); border-radius: var(--sm-radius); padding: 1.25rem 1.3rem; box-shadow: var(--sm-shadow); margin-top: 1rem; }
.sm-card-title { font-size: 1.05rem; font-weight: 700; margin: 0 0 .35rem; color: var(--sm-ink); }
.sm-card-sub { color: var(--sm-muted); font-size: .92rem; margin: 0 0 .8rem; }

/* Result panel */
.sm-result { border-radius: var(--sm-radius); padding: 1.3rem 1.4rem; border: 1px solid var(--sm-line); box-shadow: var(--sm-shadow); background: var(--sm-card); margin-top: 1.1rem; }
.sm-result.is-spam { border-color: #f3c9c9; background: linear-gradient(180deg, var(--sm-spam-soft), #fff 60%); }
.sm-result.is-ham { border-color: #c4e6d4; background: linear-gradient(180deg, var(--sm-ham-soft), #fff 60%); }
.sm-verdict-row { display: flex; align-items: center; justify-content: space-between; gap: 1rem; flex-wrap: wrap; }
.sm-badge { display: inline-flex; align-items: center; gap: .5rem; font-weight: 800; font-size: 1.25rem; letter-spacing: -.01em; padding: .45rem .95rem; border-radius: 999px; }
.sm-badge.is-spam { color: #fff; background: var(--sm-spam); }
.sm-badge.is-ham { color: #fff; background: var(--sm-ham); }
.sm-badge .sm-dot { width: .55rem; height: .55rem; border-radius: 50%; background: #fff; }
.sm-confidence-pill { font-size: .82rem; font-weight: 700; color: var(--sm-muted); background: var(--sm-paper); border: 1px solid var(--sm-line); padding: .3rem .7rem; border-radius: 999px; }

/* Probability bar */
.sm-prob { margin-top: 1.1rem; }
.sm-prob-labels { display: flex; justify-content: space-between; font-size: .82rem; color: var(--sm-muted); margin-bottom: .35rem; }
.sm-prob-track { position: relative; height: 12px; border-radius: 999px; background: #eef1ef; overflow: hidden; border: 1px solid var(--sm-line); }
.sm-prob-fill { height: 100%; border-radius: 999px; background: var(--sm-spam); }
.sm-prob-fill.is-ham { background: var(--sm-ham); }
.sm-prob-threshold { position: absolute; top: -3px; bottom: -3px; width: 2px; background: var(--sm-ink); }
.sm-prob-legend { display: flex; justify-content: space-between; font-size: .72rem; color: var(--sm-muted); margin-top: .3rem; }

/* Stats grid */
.sm-stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: .7rem; margin-top: 1.1rem; }
.sm-stat { background: var(--sm-card); border: 1px solid var(--sm-line); border-radius: 12px; padding: .7rem .8rem; }
.sm-stat .sm-stat-label { font-size: .72rem; color: var(--sm-muted); text-transform: uppercase; letter-spacing: .04em; }
.sm-stat .sm-stat-value { font-size: 1.15rem; font-weight: 800; color: var(--sm-ink); margin-top: .15rem; }

/* Explanation note */
.sm-note { margin-top: 1rem; background: var(--sm-accent-soft); border: 1px solid #d3e8de; border-radius: 12px; padding: .85rem 1rem; font-size: .9rem; color: #22503f; }
.sm-note strong { color: #164a39; }

/* Input hints */
.sm-hint { color: var(--sm-muted); font-size: .85rem; margin-top: .2rem; }
.sm-counter { color: var(--sm-muted); font-size: .78rem; }

/* Buttons */
.stButton > button[kind="primary"] { background: var(--sm-accent); border-color: var(--sm-accent); font-weight: 700; }
.stButton > button[kind="primary"]:hover { background: #1a6a50; border-color: #1a6a50; }

/* Small badges in sidebar */
.sm-kv { display: flex; justify-content: space-between; gap: .8rem; padding: .35rem 0; border-bottom: 1px dashed var(--sm-line); font-size: .86rem; }
.sm-kv span:first-child { color: var(--sm-muted); }
.sm-kv span:last-child { font-weight: 700; text-align: right; }

/* Responsive */
@media (max-width: 640px) {
    .block-container { padding-left: 1rem; padding-right: 1rem; padding-top: 1.2rem; }
    .sm-result { padding: 1.05rem; }
    .sm-badge { font-size: 1.1rem; }
    .sm-title { font-size: 1.7rem; }
    .sm-stats { grid-template-columns: repeat(2, 1fr); }
}
</style>
"""

CONFIDENCE_EXPLANATION = (
    "<strong>What the number means.</strong> The percentages are the model's "
    "<strong>estimated probability</strong> that the message is spam or genuine, "
    "from a TF-IDF + classifier pipeline"
    "{calibration_clause}. A verdict of spam means the estimated spam "
    "probability is at or above the <strong>decision threshold</strong>. "
    "<strong>Confidence</strong> is simply the estimate assigned to the chosen "
    "label; a higher value means the model is more sure <em>relative to its own "
    "training</em>. These numbers are <strong>not guaranteed truth</strong> and "
    "not the real-world chance an email is malicious. The model was trained on a "
    "historical 2003 corpus, so treat results as a hint, not a safety decision — "
    "don't open links or attachments solely on this verdict."
)

CALIBRATED_CLAUSE = ", whose probabilities are calibrated with cross-validation against this dataset"
UNCALIBRATED_CLAUSE = ""


# --------------------------------------------------------------------------- #
# Model loading (cached; invalidated when the artifact changes)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def get_model(path_string: str, modified_ns: int):
    """Cache the fitted pipeline and invalidate it when the artifact changes."""
    del modified_ns
    return load_model(Path(path_string))


@st.cache_data(show_spinner=False)
def get_evaluation(path_string: str, modified_ns: int) -> dict:
    """Load the generated evaluation report (no fabricated numbers)."""
    del modified_ns
    try:
        with Path(path_string).open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #
def _init_state() -> None:
    st.session_state.setdefault("subject_input", "")
    st.session_state.setdefault("body_input", "")
    st.session_state.setdefault("last_prediction", None)
    st.session_state.setdefault("analysis_count", 0)


def clear_inputs() -> None:
    """Clear the email fields and any shown result (keep threshold setting)."""
    st.session_state.subject_input = ""
    st.session_state.body_input = ""
    st.session_state.last_prediction = None


def reset_all(default_threshold: float) -> None:
    """Clear inputs, clear result, and restore the recommended threshold."""
    clear_inputs()
    st.session_state.spam_threshold = float(default_threshold)


def _word_count(text: str) -> int:
    return len(text.split())


# --------------------------------------------------------------------------- #
# Result panel rendering (fixed markup + numbers only; user text is escaped)
# --------------------------------------------------------------------------- #
def render_result(prediction, *, subject: str, body: str, calibrated: bool) -> None:
    is_spam = prediction.is_spam
    css = "is-spam" if is_spam else "is-ham"
    verdict = "SPAM" if is_spam else "GENUINE (HAM)"
    spam_pct = prediction.spam_probability * 100.0
    ham_pct = prediction.ham_probability * 100.0
    threshold_pct = prediction.threshold * 100.0
    confidence_pct = prediction.confidence * 100.0
    margin = abs(prediction.spam_probability - prediction.threshold) * 100.0

    calibration_clause = CALIBRATED_CLAUSE if calibrated else UNCALIBRATED_CLAUSE
    explanation = CONFIDENCE_EXPLANATION.format(calibration_clause=calibration_clause)

    # Input statistics (about YOUR input, not a model score).
    combined = f"{subject} {body}".strip()
    words = _word_count(combined)
    chars = len(combined)

    badge_icon = "&#9888;" if is_spam else "&#10003;"

    panel = f"""
    <div class="sm-result {css}" role="status" aria-live="polite">
        <div class="sm-verdict-row">
            <span class="sm-badge {css}"><span aria-hidden="true">{badge_icon}</span>{html.escape(verdict)}</span>
            <span class="sm-confidence-pill">Confidence: {confidence_pct:.1f}% &middot; {html.escape(prediction.confidence_band)}</span>
        </div>
        <div class="sm-prob">
            <div class="sm-prob-labels">
                <span>Estimated spam probability: <strong>{spam_pct:.1f}%</strong></span>
                <span>Estimated genuine (ham): <strong>{ham_pct:.1f}%</strong></span>
            </div>
            <div class="sm-prob-track">
                <div class="sm-prob-fill {css}" style="width:{spam_pct:.1f}%"></div>
                <div class="sm-prob-threshold" style="left:{threshold_pct:.1f}%"></div>
            </div>
            <div class="sm-prob-legend"><span>0% ham</span><span>threshold {threshold_pct:.0f}%</span><span>100% spam</span></div>
        </div>
        <div class="sm-stats">
            <div class="sm-stat"><div class="sm-stat-label">Spam score</div><div class="sm-stat-value">{spam_pct:.1f}%</div></div>
            <div class="sm-stat"><div class="sm-stat-label">Genuine score</div><div class="sm-stat-value">{ham_pct:.1f}%</div></div>
            <div class="sm-stat"><div class="sm-stat-label">Threshold</div><div class="sm-stat-value">{threshold_pct:.0f}%</div></div>
            <div class="sm-stat"><div class="sm-stat-label">Margin</div><div class="sm-stat-value">{margin:.1f} pts</div></div>
            <div class="sm-stat"><div class="sm-stat-label">Words</div><div class="sm-stat-value">{words}</div></div>
            <div class="sm-stat"><div class="sm-stat-label">Characters</div><div class="sm-stat-value">{chars}</div></div>
        </div>
        <div class="sm-note">{explanation}</div>
    </div>
    """
    st.markdown(panel, unsafe_allow_html=True)


def render_performance(evaluation: dict, model_meta: dict) -> None:
    """Show measured model performance read from the generated report."""
    test = evaluation.get("test", {})
    metrics = test.get("metrics", {})
    calibration = evaluation.get("calibration", {})
    dataset = evaluation.get("dataset", {})
    threshold = evaluation.get("threshold", {})

    with st.expander("Model performance & provenance (measured, not fabricated)", expanded=False):
        if not metrics:
            st.info("No generated evaluation report found. Run `python train.py` to produce measured metrics.")
            return
        st.markdown(
            '<div class="sm-card-title">Held-out test set results</div>'
            '<div class="sm-card-sub">Single honest evaluation on data never used for training, tuning, or threshold selection.</div>',
            unsafe_allow_html=True,
        )
        rows = [
            ("Selected model", test.get("model", model_meta.get("selected_model", "—"))),
            ("Accuracy", _pct(metrics.get("accuracy"))),
            ("Spam precision", _pct(metrics.get("spam_precision"))),
            ("Spam recall", _pct(metrics.get("spam_recall"))),
            ("Spam F1", _pct(metrics.get("spam_f1"))),
            ("Macro F1", _pct(metrics.get("macro_f1"))),
            ("Genuine (ham) precision", _pct(metrics.get("ham_precision"))),
            ("False-positive rate", _pct(metrics.get("false_positive_rate"))),
            ("Probability calibration", "applied" if calibration.get("applied") else "not applied"),
            ("Test Brier score", _num(calibration.get("test_calibration", {}).get("brier_score"))),
            ("Recommended threshold", _pct(threshold.get("value"))),
            ("Test messages", str(_test_total(test))),
        ]
        body = "".join(
            f'<div class="sm-kv"><span>{html.escape(str(label))}</span><span>{html.escape(str(value))}</span></div>'
            for label, value in rows
        )
        st.markdown(body, unsafe_allow_html=True)

        cm = test.get("confusion_matrix", {}).get("values")
        if cm and len(cm) == 2:
            st.markdown(
                "**Confusion matrix** (rows = actual, columns = predicted):",
            )
            st.table(
                {
                    "": ["Actual ham", "Actual spam"],
                    "Predicted ham": [cm[0][0], cm[1][0]],
                    "Predicted spam": [cm[0][1], cm[1][1]],
                }
            )
        st.caption(
            "Metrics are from the last `python train.py` run on the historical SpamAssassin corpus. "
            "False-positive rate = genuine emails incorrectly flagged as spam. "
            "A strong score here does not guarantee performance on modern mail."
        )
        ds = dataset
        if ds:
            st.caption(
                f"Dataset: {ds.get('name', 'Apache SpamAssassin Public Mail Corpus')} · "
                f"clean rows {ds.get('clean_rows', '—')} · "
                f"ham {ds.get('class_counts_after_cleaning', {}).get('ham', '—')} · "
                f"spam {ds.get('class_counts_after_cleaning', {}).get('spam', '—')}"
            )


def _pct(value) -> str:
    return f"{value * 100:.1f}%" if isinstance(value, (int, float)) else "—"


def _num(value) -> str:
    return f"{value:.4f}" if isinstance(value, (int, float)) else "—"


def _test_total(test: dict) -> int:
    values = test.get("confusion_matrix", {}).get("values", [])
    return int(sum(sum(row) for row in values)) if values else 0


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
def main() -> None:
    st.set_page_config(
        page_title=f"{APP_NAME} | Email spam checker",
        page_icon="📨",
        layout="centered",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    _init_state()

    model_file = MODEL_PATH
    # Optional trusted read-only override for deployments.
    override = os.environ.get("SIFTMAIL_MODEL_PATH")
    if override:
        model_file = Path(override).expanduser().resolve()

    # ---- Header ----------------------------------------------------------- #
    st.markdown(
        f"""
        <div class="sm-hero">
            <div class="sm-eyebrow">SiftMail · v{html.escape(__version__)}</div>
            <h1 class="sm-title">{APP_NAME}</h1>
            <p class="sm-subtitle">{APP_TAGLINE}. Paste a subject and message, then click
            <strong>Analyse Email / Detect Spam</strong>. The verdict comes from a locally
            trained scikit-learn pipeline — no email is stored.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---- Model availability ---------------------------------------------- #
    if not model_file.is_file():
        st.info("No trained model artifact was found yet.")
        st.code("python download_data.py\npython train.py\nstreamlit run app.py", language="bash")
        st.caption(
            "Training downloads the official Apache SpamAssassin corpus if missing, "
            "compares two models, calibrates probabilities, and writes a measured report."
        )
        st.stop()

    try:
        model = get_model(str(model_file), model_file.stat().st_mtime_ns)
    except (OSError, ValueError):
        st.error("The saved model could not be loaded. Re-run `python train.py` to rebuild it, then reload.")
        st.stop()

    meta = load_model_meta(model_file)
    info = model_info(model, meta)
    default_threshold = float(info["spam_threshold"])
    default_threshold = min(MAX_THRESHOLD, max(MIN_THRESHOLD, default_threshold))
    st.session_state.setdefault("spam_threshold", default_threshold)
    calibrated = bool(info["calibrated"])

    eval_path = EVALUATION_PATH
    evaluation = get_evaluation(str(eval_path), eval_path.stat().st_mtime_ns if eval_path.is_file() else 0)

    # ---- Sidebar ---------------------------------------------------------- #
    with st.sidebar:
        st.header("Decision settings")
        st.slider(
            "Spam threshold",
            min_value=MIN_THRESHOLD,
            max_value=MAX_THRESHOLD,
            step=0.05,
            key="spam_threshold",
            help=(
                "Messages with estimated spam probability at or above this value are labelled spam. "
                "Lowering it catches more spam but may flag more genuine email; raising it reduces "
                "false positives. This changes the decision rule, not the model."
            ),
        )
        st.button(
            "Reset to recommended threshold",
            on_click=_reset_threshold_only,
            args=(default_threshold,),
            width="stretch",
        )
        st.caption(f"Recommended (chosen on validation): {default_threshold:.0%}")

        st.divider()
        st.subheader("Model")
        st.markdown(
            "".join(
                [
                    f'<div class="sm-kv"><span>Classifier</span><span>{html.escape(str(info["selected_model"]))}</span></div>',
                    f'<div class="sm-kv"><span>Probabilities</span><span>{"calibrated" if calibrated else "uncalibrated"}</span></div>',
                    f'<div class="sm-kv"><span>Version</span><span>{html.escape(str(info["version"] or __version__))}</span></div>',
                ]
            ),
            unsafe_allow_html=True,
        )
        st.caption("Source: Apache SpamAssassin Public Mail Corpus (historical, 2003). Not a production spam filter.")

    # ---- Email input section --------------------------------------------- #
    st.markdown(
        '<div class="sm-card-title">Email to analyse</div>'
        '<div class="sm-card-sub">Paste or type any email. Nothing you enter is saved or sent anywhere; it is processed in memory for one prediction.</div>',
        unsafe_allow_html=True,
    )

    st.text_input(
        "Subject (optional)",
        key="subject_input",
        max_chars=MAX_SUBJECT_CHARS,
        placeholder="e.g. Your account update",
        help=f"Optional subject line. Max {MAX_SUBJECT_CHARS:,} characters.",
    )
    st.text_area(
        "Email body or message",
        key="body_input",
        height=240,
        max_chars=MAX_MESSAGE_CHARS,
        placeholder="Paste the email text you want to inspect...",
        help=f"Paste the message body. Empty input and messages over {MAX_MESSAGE_CHARS:,} characters are rejected.",
    )

    current_len = len(st.session_state.get("body_input", "")) + len(st.session_state.get("subject_input", ""))
    st.markdown(
        f'<div class="sm-counter">{current_len:,} / {MAX_MESSAGE_CHARS:,} characters used</div>',
        unsafe_allow_html=True,
    )

    # ---- Action buttons --------------------------------------------------- #
    analyse_col, clear_col, reset_col = st.columns([2, 1, 1])
    with analyse_col:
        analyse_clicked = st.button(
            "🔍 Analyse Email / Detect Spam",
            type="primary",
            width="stretch",
            key="analyse_button",
        )
    with clear_col:
        st.button("Clear input", width="stretch", on_click=clear_inputs, key="clear_button")
    with reset_col:
        st.button(
            "Reset",
            width="stretch",
            on_click=reset_all,
            args=(default_threshold,),
            key="reset_button",
        )

    # ---- Classification --------------------------------------------------- #
    if analyse_clicked:
        subject = st.session_state.get("subject_input", "")
        body = st.session_state.get("body_input", "")
        try:
            text = compose_message(subject, body)
            prediction = predict_message(
                model,
                text,
                threshold=float(st.session_state.get("spam_threshold", default_threshold)),
            )
            st.session_state.last_prediction = {
                "prediction": prediction,
                "subject": subject,
                "body": body,
                "calibrated": calibrated,
            }
            st.session_state.analysis_count = st.session_state.get("analysis_count", 0) + 1
        except (TypeError, ValueError):
            st.session_state.last_prediction = None
            st.error("Please enter a valid, non-empty email. Check the subject/body and length limits, then try again.")
        except Exception:
            # Safe error: never expose internal system details.
            st.session_state.last_prediction = None
            st.error("We couldn't analyse this message right now. Please try again.")

    # ---- Result panel ----------------------------------------------------- #
    last = st.session_state.get("last_prediction")
    if last:
        render_result(
            last["prediction"],
            subject=last["subject"],
            body=last["body"],
            calibrated=bool(last["calibrated"]),
        )

    # ---- How it works + performance -------------------------------------- #
    with st.expander("How this prediction works"):
        st.write(
            "The same saved scikit-learn pipeline used during training applies TF-IDF "
            "(word unigrams + bigrams, sublinear term frequency) before classification. "
            + ("Probabilities are calibrated with cross-validation. " if calibrated else "")
            + "The estimated spam probability is compared with the selected threshold to decide spam vs genuine. "
            "A low score does not prove a message is safe; do not use this to decide whether to open links or attachments."
        )
    render_performance(evaluation, meta)

    analysed = st.session_state.get("analysis_count", 0)
    if analysed:
        st.caption(f"Messages analysed this session: {analysed}")


def _reset_threshold_only(default_threshold: float) -> None:
    st.session_state.spam_threshold = float(default_threshold)


if __name__ == "__main__":
    main()
