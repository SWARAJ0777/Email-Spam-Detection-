# SiftMail — Email Spam Detection

A lightweight, end-to-end **email** spam classifier with a polished interactive dashboard.
It parses real email archives from the Apache SpamAssassin Public Mail Corpus, tunes and
compares TF-IDF classifiers, chooses a **false-positive-aware decision threshold on a
validation split**, evaluates once on a held-out test split, and serves predictions through
a responsive Streamlit interface.

> **Educational project, not a production mail-security product.** The corpus is historical
> (2003) and small. Results describe this dataset and split — not modern inboxes. The score is
> a model estimate, **not** the real-world probability that an email is malicious, and a low
> score does **not** prove an email is safe.

---

## 1. Overview & objectives

The upgrade keeps the original project architecture (Python package + Streamlit app + optional
React explorer) and improves it where it matters:

- **User experience** — a clean light dashboard with dedicated email input, a prominent
  *Analyse Email / Detect Spam* action, Clear input / Reset controls, an immediate result panel,
  visual Spam vs Genuine styling, probability indicators, and a plain-language explanation.
- **Model reliability** — a reproducible hyperparameter search over TF-IDF + two classifier
  families (Multinomial Naive Bayes and Logistic Regression), selection on validation spam F1
  with a lower-false-positive tie-breaker, a threshold chosen on validation, optional probability
  calibration decided on validation (never test), and honest reporting of precision, recall,
  F1, accuracy, confusion matrix, and false-positive rate.
- **Robustness & security** — strict input validation/sanitisation, safe error messages, no raw
  HTML rendering of user content, no storage or logging of submitted email, and a documented
  joblib trust boundary.
- **Maintainability** — small focused modules, consistent naming, a single shared preprocessing
  pipeline for training and inference, and a test suite that includes an end-to-end dashboard
  smoke test.

---

## 2. Key features

### Dashboard
- Responsive light theme (desktop, tablet, mobile) with subtle depth and readable typography.
- Dedicated email section: optional **subject** + **body**, character counter and limits.
- **Analyse Email / Detect Spam** primary button, plus **Clear input** and **Reset** controls.
- Result panel that is visually distinct for **Spam** (red) vs **Genuine/Ham** (green).
- Estimated spam/ham probabilities, chosen decision threshold, margin, confidence band, and
  input statistics (words, characters) — no decorative charts.
- Explanations distinguish an **estimated model probability** from guaranteed truth.
- Sidebar: adjustable threshold + *Reset to recommended threshold*, model/version info.
- A *Model performance & provenance* panel reads measured metrics from the generated report.

### Machine learning
- TF-IDF word unigrams + bigrams, sublinear TF, accent stripping, configurable `min_df`.
- Small reproducible grid search per model family (validation only).
- Multinomial Naive Bayes vs Logistic Regression comparison.
- False-positive-aware model selection and threshold selection.
- Optional sigmoid probability calibration, applied only if it improves validation Brier score.
- Single honest test-set evaluation at the chosen threshold (and a reference view at 0.5).
- Confusion matrix image + machine-readable evaluation JSON.

### Engineering
- One shared `TfidfVectorizer` pipeline for training and inference (no drift).
- Atomic writes for the model/report artifacts.
- Deterministic seeds and explicit, documented methodology.
- No API keys, secrets, database, or telemetry.

---

## 3. Technology stack

| Layer | Technology |
| --- | --- |
| Language (backend) | Python 3.11+ (tested on 3.12 and 3.14) |
| ML | scikit-learn (TF-IDF, Naive Bayes, Logistic Regression, calibration) |
| Data | pandas, NumPy |
| Visualization (offline) | Matplotlib, Seaborn (confusion matrix, notebook) |
| Web dashboard | Streamlit |
| Persistence | joblib (trusted artifacts only) |
| Tests | pytest, Streamlit `AppTest` |
| Optional explorer | React 19, TypeScript, Vite 7, Tailwind CSS 4 |

Python dependencies are declared in `requirements.txt` (runtime + training) and
`requirements-dev.txt` (tests + notebooks). Frontend dependencies are in `package.json`.

---

## 4. Project structure

```text
email-spam-detection-project/
├── app.py                      # Streamlit prediction dashboard
├── streamlit_app.py            # Community Cloud entry point (calls app.main)
├── download_data.py            # Download the official email archives
├── train.py                    # Training / evaluation entry point
├── requirements.txt            # Pinned runtime + training dependencies
├── requirements-dev.txt        # Tests + notebook dependencies
├── README.md
├── .streamlit/
│   └── config.toml             # Light theme (no secrets)
├── spam_detection/
│   ├── __init__.py             # Package version
│   ├── config.py               # Paths, palette, thresholds, settings
│   ├── data.py                 # Download, MIME parsing, cleaning, audit
│   ├── features.py             # TF-IDF + classifier pipelines and search grid
│   ├── predict.py              # Validation, threshold logic, inference, artifacts
│   └── train.py                # Split, tune, calibrate, threshold, evaluate, save
├── tests/
│   ├── test_app.py             # End-to-end Streamlit dashboard smoke test
│   ├── test_data.py            # MIME parsing, label/duplicate cleaning
│   ├── test_prediction.py      # Input validation, spam/ham, save/load
│   └── test_training.py        # Threshold, calibration, audit, metadata
├── notebooks/
│   └── 01_email_spam_eda.ipynb # Exploratory data analysis
├── data/raw/                   # Downloaded archives (not committed)
├── models/
│   ├── email_spam_pipeline.joblib
│   └── email_spam_pipeline.meta.json
├── reports/
│   ├── evaluation.json         # Measured report (source of truth)
│   └── confusion_matrix.png
├── public/evaluation.json      # Same report consumed by the React explorer
├── index.html
├── package.json
├── package-lock.json
├── tsconfig.json
├── vite.config.ts
└── src/
    ├── App.tsx
    ├── index.css
    └── main.tsx
```

`data/raw/` is git-ignored because the corpus is copyrighted. The **trained model and measured
reports are committed** so the Streamlit app works immediately after deployment without a
training step. Regenerate them locally with the commands below when you change the model.

---

## 5. Dataset

Source: [Apache SpamAssassin Public Mail Corpus](https://spamassassin.apache.org/old/publiccorpus/)
(official archive), specifically:

| Archive | Label | Documented messages |
| --- | --- | ---: |
| `20030228_easy_ham.tar.bz2` | ham (genuine) | 2,500 |
| `20030228_spam.tar.bz2` | spam | 500 |

- `download_data.py` (and `train.py`) download these two archives into `data/raw/` and verify
  they are readable bzip2 tars. Existing valid files are reused; downloads use a `.part` file
  and are atomically renamed.
- The corpus README states the messages remain copyrighted by their senders and explicitly warns
  against replaying them through live email systems. Use them only for offline research here.
- Archive folder names supply labels. Messages are parsed as MIME; subject plus visible text
  body are extracted. Attachments, scripts, styles, and non-text parts are ignored.
- Cleaning normalises labels/text (NFKC + whitespace), removes missing/empty text, drops exact
  duplicates, and excludes text that appears with conflicting labels.

This repository does **not** commit the corpus. It **does** commit the trained model
(`models/email_spam_pipeline.joblib`) and the measured evaluation files so Streamlit Community
Cloud can serve predictions without downloading data or retraining on startup.

---

## 6. Installation & environment setup

Python **3.11+** is required (tested on Python **3.12** and **3.14**).

Use `requirements.txt` for just the dashboard + training, or `requirements-dev.txt` for the full
local development environment (adds pytest and JupyterLab).

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt   # or requirements.txt for app + training only
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-dev.txt   # or requirements.txt for app + training only
```

### Optional React explorer (Node.js 20+)

```bash
npm install
npm run dev      # local dev server
npm run build    # production single-file build in dist/
```

---

## 7. Step-by-step execution

```bash
# 1) (optional) download the two official archives explicitly
python download_data.py

# 2) train, tune, calibrate (if it helps), evaluate, and save artifacts
python train.py

# 3) run the dashboard (either entry point works)
streamlit run streamlit_app.py
# or: streamlit run app.py

# 4) run the full test suite (requires requirements-dev.txt)
pytest -q
```

`python train.py` needs network access the first time (to fetch the archives). Later runs reuse
`data/raw/`. Training writes:

```text
models/email_spam_pipeline.joblib
models/email_spam_pipeline.meta.json
reports/evaluation.json
reports/confusion_matrix.png
public/evaluation.json
```

To regenerate the React explorer with the latest metrics, run `python train.py` before
`npm run build`.

### Upload to GitHub

Use the clean project folder as the repository root (do **not** upload `node_modules/`, `dist/`,
or `data/raw/*`; `.gitignore` already excludes them):

```bash
cd email-spam-detection-project-github
git init
git add .
git commit -m "SiftMail: email spam detection dashboard"
git branch -M main
git remote add origin https://github.com/<your-user>/<your-repo>.git
git push -u origin main
```

What gets committed: all source, tests, the **trained model** (`models/email_spam_pipeline.joblib`
+ metadata), measured reports, and the Streamlit theme config. The copyrighted raw email archives
stay out of Git and are downloaded only when you run `python train.py`.

### Deploy on Streamlit Community Cloud

1. Push the folder to a GitHub repository (commands above).
2. Open <https://share.streamlit.io> → **Create app** → choose the repository and `main` branch.
3. Set **Main file path** to `streamlit_app.py` (or `app.py`; both work).
4. In **Advanced settings**, choose **Python 3.12** (recommended; 3.13/3.14 also work with the
   pinned requirements). Community Cloud does not read `runtime.txt`; select the version in the UI.
5. Click **Deploy**. No corpus download or training is needed because the model artifact is
   already in the repository.

If you retrain later, commit the refreshed `models/`, `reports/`, and `public/evaluation.json`
files so the deployed app and its metrics panel stay in sync. The pins in `requirements.txt`
(`scikit-learn==1.9.0`, `numpy==2.5.1`, etc.) match the included artifact; changing them without
retraining can make the saved model unloadable.

---

## 8. Model architecture & ML workflow

```
Raw MIME archives
   └─ extract subject + visible body (HTML stripped to text)
      └─ Unicode NFKC + whitespace normalisation
         └─ remove empties / exact duplicates / conflicting-label text
            └─ stratified 70/15/15 split (random_state = 42)
               ├─ TRAIN (fit TF-IDF + classifier)
               ├─ VALIDATION (tune + choose model, calibration, threshold)
               └─ TEST (touched once, final report only)
                  └─ Pipeline: TfidfVectorizer → classifier (→ optional calibration)
```

**Pipeline** (`spam_detection/features.py`): TF-IDF word 1–2 grams, `strip_accents="unicode"`,
`sublinear_tf=True`, `max_df=0.98`, `min_df` tuned, then either:

- **Multinomial Naive Bayes** with `alpha` tuned, or
- **Logistic Regression** with `C` tuned (and `max_iter=2000`).

**Leakage prevention**

1. Exact duplicate texts are removed before splitting so copies cannot cross partitions.
2. The split is stratified with a fixed seed and reproducible.
3. TF-IDF lives inside each pipeline and is fit on training text only during comparison.
4. Model/hyperparameters, calibration choice, and the threshold are selected on validation.
5. The test split is used exactly once, for final reporting — never for selection.
6. After selection, a fresh pipeline is fit on **train + validation** for the shipped artifact.

**Tuning.** A small, reproducible grid per family:

| Axis | Values |
| --- | --- |
| TF-IDF `ngram_range` / `min_df` | `(1,1)/1`, `(1,1)/2`, `(1,2)/1`, `(1,2)/2`, `(1,2)/3`, `(1,3)/2` |
| Naive Bayes `alpha` | `0.1`, `0.5`, `1.0` |
| Logistic Regression `C` | `0.5`, `1.0`, `3.0` |

Each candidate is scored on validation using **spam F1**, with tie-breakers:
**lower ham false-positive rate → higher spam recall → higher ham precision → higher accuracy**.
Accuracy alone never selects.

**Calibration.** The chosen classifier is optionally wrapped in
`CalibratedClassifierCV(method="sigmoid", cv=3)` (TF-IDF remains outside calibration). Sigmoid
calibration is applied **only if it lowers validation Brier score**; the choice is recorded and
made on validation, never test.

**Threshold.** Candidate spam thresholds (bounded to 0.05–0.95) are scanned on validation scores.
The rule maximises spam F1, then prefers a **lower ham false-positive rate**, then higher spam
recall, then higher ham precision, then a higher (more conservative) threshold. The chosen value
is stored on the model artifact (`spam_threshold_`) and used as the dashboard default. Users can
adjust it; the UI explains the trade-off.

---

## 9. Evaluation methodology & measured results

Metrics: accuracy, macro F1, spam precision/recall/F1, ham precision/recall, false-positive rate
(genuine mail flagged as spam), false-negative rate, and a confusion matrix. A Brier score and a
binned reliability table are recorded for calibration honesty.

### Measured run (real, reproducible)

Run on **2026-12-02** with Python **3.14.6**, scikit-learn **1.9.0**, pandas **3.0.3**,
NumPy **2.5.1**, Streamlit **1.58.0**, random seed **42**.

**Data quality**

| Step | Count |
| --- | ---: |
| Messages parsed | 3,000 |
| Duplicate texts removed | 47 |
| Conflicting-label texts removed | 0 |
| Empty-text rows | 0 |
| Clean messages | 2,953 |
| — ham / spam after cleaning | 2,472 / 481 |

**Split:** 2,067 train · 443 validation · 443 test (stratified). Final refit on 2,510 rows
(train + validation).

**Validation comparison (at the default 0.5 cutoff, before threshold tuning)**

| Candidate | Accuracy | Spam precision | Spam recall | Spam F1 | Ham FPR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Multinomial Naive Bayes (selected) | 98.42% | 100.00% | 90.28% | 94.89% | 0.00% |
| Logistic Regression | 98.19% | 100.00% | 88.89% | 94.12% | 0.00% |

Selected configuration: **Multinomial Naive Bayes**, TF-IDF `ngram_range=(1,2)`, `min_df=3`,
`alpha=0.1`.

**Calibration decision (validation Brier, lower is better)**

| Variant | Validation Brier |
| --- | ---: |
| Uncalibrated | 0.01295 |
| Sigmoid-calibrated | 0.01676 |

Calibration therefore was **not applied** for this run (it did not improve validation Brier).
The UI labels probabilities as uncalibrated when that is the case. Test Brier (uncalibrated):
**0.01104**.

**Threshold (chosen on validation): 0.1165**

At that threshold on validation: accuracy 99.32%, spam precision 100.00%, spam recall 95.83%,
spam F1 97.87%, ham FPR 0.00%.

**Final held-out test set (443 messages, threshold = 0.1165)**

| Metric | Result |
| --- | ---: |
| Accuracy | 98.87% |
| Macro F1 | 97.89% |
| Spam precision | 98.55% |
| Spam recall | 94.44% |
| Spam F1 | 96.45% |
| Ham precision | 98.93% |
| Ham recall | 99.73% |
| False-positive rate (genuine flagged spam) | 0.27% |
| False-negative rate (spam missed) | 5.56% |

Confusion matrix (rows actual, columns predicted):

| Actual \ Predicted | Ham | Spam |
| --- | ---: | ---: |
| Ham | 370 | 1 |
| Spam | 4 | 68 |

For reference, the same test split at a plain 0.5 cutoff gives accuracy 98.87%, spam precision
100.00%, spam recall 93.06%, spam F1 96.40%, and ham FPR 0.00%. The validation-selected threshold
trades one genuine-mail false positive for slightly higher spam recall; this is an honest,
measured trade-off, not a guarantee.

> These numbers come from one reproducible split of a historical corpus. They are **not**
> generalized standalone claims about modern email. `reports/evaluation.json` is the source of
> truth for the latest run; the dashboard and README should be read together.

**Why these choices reduce false positives:** candidates and thresholds are ranked with the ham
false-positive rate immediately after spam F1; the confusion matrix and FPR are reported openly;
and the UI never implies a low spam score means "safe".

---

## 10. Using the interactive dashboard

1. Run `python train.py` once (creates the model artifact), then `streamlit run app.py`.
2. Paste a subject (optional) and the email body into the input section.
3. Click **Analyse Email / Detect Spam**.
4. Read the result panel:
   - **Spam** (red) or **Genuine (HAM)** (green) verdict.
   - Estimated **spam** and **ham** probabilities.
   - The **decision threshold** and the **margin** between the spam estimate and the threshold.
   - A **confidence band** (Strong / Moderate / Weak) for the chosen label.
   - Input **word/character counts**.
   - A plain-language explanation of what the numbers do and do not mean.
5. Use **Clear input** to empty the fields and dismiss the result; use **Reset** to also restore
   the recommended threshold.
6. In the sidebar, adjust the **spam threshold** or click *Reset to recommended threshold*.
7. Expand **Model performance & provenance** to view measured metrics from the latest report.

**What "confidence" means here.** The percentages are the model's estimated probability for each
class. *Confidence* is the estimate assigned to the label that was chosen; a higher value means
the model is more sure relative to its own training. It is **not** a guarantee, and it is **not**
the real-world probability that an email is malicious. Calibration, when applied, only makes the
estimates fit historical data better — it does not make them true for your inbox.

**Privacy.** Submitted text is processed in memory for one prediction and then discarded. The app
does not write email content to disk, does not log it, and does not transmit it.

---

## 11. Tests

```bash
pip install -r requirements-dev.txt   # includes pytest
pytest -q
```

The suite covers MIME parsing, label/duplicate cleaning, dataset auditing, threshold selection,
false-positive tie-breaking, probability/calibration output, input validation and sanitisation,
spam/ham prediction paths, model save/load with metadata, and an **end-to-end Streamlit `AppTest`**
that loads the app, clicks buttons, and checks Spam/Genuine panels plus Clear/Reset behaviour.

On the reference environment (2026-12-02): **26 tests passed**. Tests use small explicit fixtures
to exercise code paths; their outputs are **not** the corpus benchmark and are never reported as
model performance.

---

## 12. React explorer (optional)

The repository also contains a static React/Vite page that explains the project and renders the
**measured** evaluation from `public/evaluation.json`. It is a project explorer, not the
classifier — the working dashboard is Streamlit.

```bash
npm install
npm run dev     # development
npm run build   # single-file production build in dist/
```

It shows a no-results state if no report exists (no placeholder scores). Its light theme matches
the Streamlit palette.

---

## 13. Security considerations

- **Input validation & sanitisation:** subject/body must be strings; control/NUL characters are
  stripped; empty/whitespace-only, non-string, and over-length inputs are rejected (subject
  500 chars, message 100,000 chars). Inputs are normalised identically to training.
- **No unsafe rendering:** user content is never rendered as raw HTML. The dashboard's custom
  HTML contains fixed copy and numeric outputs only; escaping is applied defensively. Markup such
  as `<script>` is treated as ordinary text.
- **No storage/logging of email:** submissions are processed in memory for one prediction; no
  database, no disk writes, no request logging of message content.
- **Safe errors:** the UI shows generic, actionable messages and never exposes stack traces or
  internal paths.
- **No secrets:** the project needs no API keys or credentials. `.streamlit/secrets.toml` and
  `.env*` are git-ignored.
- **Dependency hygiene:** the runtime/training dependencies are pinned to versions tested with the
  committed model artifact; run `pip audit` / your usual scanner before deployment.
- **Trust boundary:** `joblib` uses Python object serialisation. Only load model files created by
  this project from a trusted location — never an untrusted artifact.
- **Threshold is a decision rule, not a safety certificate.** Treat predictions as advisory.

---

## 14. Limitations

- The corpus is from 2003 and small; spam tactics, languages, and inbox distributions have
  changed. Expect different behaviour on modern mail.
- `easy_ham` is not a representative sample of all legitimate email; results may not generalize
  to new senders or non-English mail.
- Multinomial NB probabilities are often overconfident; this run's validation Brier showed no
  calibration benefit, so the shipped artifact is uncalibrated. Treat confidence as relative.
- One stratified split yields one set of numbers; variance across splits is not quantified here.
- The model is text-only (no sender reputation, headers in full, URLs, attachments, or auth
  signals) and must not be the sole basis for opening links/attachments.
- The original corpus README warns against replaying its messages through live email systems.

---

## 15. Assumptions & design decisions

- A single shared pipeline (preprocessing + model) is shipped to guarantee training/inference
  consistency.
- The dataset's archive folders are trusted for labels; conflicting duplicates are dropped rather
  than guessed.
- Validation is used for all choices (tuning, calibration, threshold); test is report-only.
- When calibration does not improve validation Brier, the uncalibrated model is kept and labelled
  honestly in the UI.
- The React explorer is kept as an optional documentation/metrics page; it does not duplicate the
  classifier.

---

## 16. Data & license note

The Apache SpamAssassin Public Mail Corpus is used here for research/education. Its messages
remain the property of their original authors, and the corpus README forbids sending them into
live email systems. This repository does not redistribute the corpus; download it from the
official source.
