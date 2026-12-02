import { useEffect, useState } from "react";

type MetricSet = {
  accuracy: number;
  macro_f1: number;
  spam_precision: number;
  spam_recall: number;
  spam_f1: number;
};

type EvaluationReport = {
  generated_utc: string;
  selection: { selected_model: string; metric: string };
  validation_comparison: Record<string, MetricSet>;
  test: {
    model: string;
    metrics: MetricSet;
    confusion_matrix: { labels: string[]; values: number[][] };
  };
};

type CommandTab = "train" | "app" | "test";

const commands: Record<CommandTab, { label: string; command: string; note: string }> = {
  train: {
    label: "Train model",
    command: "python train.py",
    note: "Downloads the official corpus if needed, tunes two model families, selects a threshold on validation, then writes the measured held-out evaluation.",
  },
  app: {
    label: "Open classifier",
    command: "streamlit run app.py",
    note: "Launches the Python dashboard. The model artifact must exist first; no browser-side mock classifier is used.",
  },
  test: {
    label: "Run tests",
    command: "pytest -q",
    note: "Runs unit tests plus an end-to-end dashboard smoke test (buttons, spam/ham panels, input validation).",
  },
};

const formatPercent = (value: number) => `${(value * 100).toFixed(1)}%`;

function EnvelopeMark() {
  return (
    <svg aria-hidden="true" viewBox="0 0 34 28" fill="none" className="brand-mark">
      <path d="M3 4.5h28v19H3z" stroke="currentColor" strokeWidth="1.6" />
      <path d="m4 6 13 10L30 6" stroke="currentColor" strokeWidth="1.6" />
      <path d="m4 22 9-8m17 8-9-8" stroke="currentColor" strokeWidth="1.6" />
    </svg>
  );
}

function ArrowIcon() {
  return (
    <svg aria-hidden="true" viewBox="0 0 20 20" fill="none" className="arrow-icon">
      <path d="M3.5 10h12m-5-5 5 5-5 5" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function HeroSignal() {
  return (
    <div className="hero-signal" role="img" aria-label="Email text flows through TF-IDF features into a classifier">
      <div className="signal-mail">
        <span className="signal-label">INCOMING MESSAGE</span>
        <div className="signal-rule signal-rule-long" />
        <div className="signal-rule signal-rule-medium" />
        <div className="signal-rule signal-rule-short" />
        <div className="signal-rule signal-rule-long signal-rule-faint" />
      </div>
      <svg className="signal-connector" viewBox="0 0 140 96" fill="none" aria-hidden="true">
        <path d="M2 48h28c20 0 18-31 38-31s18 62 38 62 19-31 32-31h2" stroke="currentColor" strokeWidth="1.4" />
        <path d="M130 42l10 6-10 6" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" />
        <circle className="signal-dot" cx="34" cy="48" r="3" fill="currentColor" />
      </svg>
      <div className="signal-features">
        <span className="signal-label">EXAMPLE TERMS</span>
        <span className="feature-token">offer</span>
        <span className="feature-token">meeting</span>
        <span className="feature-token">account</span>
      </div>
      <div className="signal-output">
        <span className="signal-label">CLASSIFIER</span>
        <span className="output-ring"><span /></span>
        <span className="output-text">spam / ham</span>
      </div>
    </div>
  );
}

function MetricTable({ report }: { report: EvaluationReport }) {
  const rows = Object.entries(report.validation_comparison);

  return (
    <div className="report-content">
      <div className="report-heading">
        <div>
          <span className="eyebrow">VALIDATION COMPARISON</span>
          <p>Both candidates scored on the same held-out validation split.</p>
        </div>
        <span className="report-generated">Generated {new Date(report.generated_utc).toLocaleDateString()}</span>
      </div>
      <div className="table-scroll">
        <table className="metric-table">
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col">Accuracy</th>
              <th scope="col">Spam precision</th>
              <th scope="col">Spam recall</th>
              <th scope="col">Spam F1</th>
              <th scope="col">Macro F1</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([name, metrics]) => (
              <tr key={name} className={name === report.selection.selected_model ? "selected-row" : ""}>
                <th scope="row">{name}{name === report.selection.selected_model && <span className="selected-label">SELECTED</span>}</th>
                <td>{formatPercent(metrics.accuracy)}</td>
                <td>{formatPercent(metrics.spam_precision)}</td>
                <td>{formatPercent(metrics.spam_recall)}</td>
                <td>{formatPercent(metrics.spam_f1)}</td>
                <td>{formatPercent(metrics.macro_f1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="selection-note">Selection rule: highest validation spam F1, then spam recall, then spam precision. Accuracy alone does not decide the winner.</p>

      <div className="test-report">
        <div className="test-title">
          <span className="eyebrow">FINAL TEST HOLDOUT</span>
          <span className="model-name">{report.test.model}</span>
        </div>
        <div className="test-metrics">
          <div><span>Accuracy</span><strong>{formatPercent(report.test.metrics.accuracy)}</strong></div>
          <div><span>Spam precision</span><strong>{formatPercent(report.test.metrics.spam_precision)}</strong></div>
          <div><span>Spam recall</span><strong>{formatPercent(report.test.metrics.spam_recall)}</strong></div>
          <div><span>Spam F1</span><strong>{formatPercent(report.test.metrics.spam_f1)}</strong></div>
          <div><span>Macro F1</span><strong>{formatPercent(report.test.metrics.macro_f1)}</strong></div>
        </div>
        <div className="confusion-wrap">
          <div>
            <span className="eyebrow">CONFUSION MATRIX</span>
            <p>Rows are actual labels; columns are predicted labels.</p>
          </div>
          <table className="confusion-table" aria-label="Confusion matrix with actual labels as rows and predicted labels as columns">
            <thead><tr><th /><th>Pred. ham</th><th>Pred. spam</th></tr></thead>
            <tbody>
              <tr><th>Actual ham</th><td>{report.test.confusion_matrix.values[0]?.[0] ?? "-"}</td><td>{report.test.confusion_matrix.values[0]?.[1] ?? "-"}</td></tr>
              <tr><th>Actual spam</th><td>{report.test.confusion_matrix.values[1]?.[0] ?? "-"}</td><td>{report.test.confusion_matrix.values[1]?.[1] ?? "-"}</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

export default function App() {
  const [report, setReport] = useState<EvaluationReport | null>(null);
  const [commandTab, setCommandTab] = useState<CommandTab>("train");
  const [copied, setCopied] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const [activeSection, setActiveSection] = useState("overview");

  useEffect(() => {
    let isMounted = true;
    const reportUrl = "/evaluation.json";

    fetch(reportUrl, { cache: "no-store" })
      .then((response) => (response.ok ? response.json() : null))
      .then((data: EvaluationReport | null) => {
        if (isMounted && data?.test?.metrics && data?.validation_comparison) setReport(data);
      })
      .catch(() => undefined);

    const sections = ["overview", "data", "method", "results", "run"]
      .map((id) => document.getElementById(id))
      .filter((section): section is HTMLElement => section !== null);
    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries.filter((entry) => entry.isIntersecting).sort((a, b) => b.intersectionRatio - a.intersectionRatio)[0];
        if (visible) setActiveSection(visible.target.id);
        entries.forEach((entry) => {
          if (entry.isIntersecting) entry.target.classList.add("is-visible");
        });
      },
      { rootMargin: "-20% 0px -55% 0px", threshold: [0, 0.25, 0.55] },
    );
    sections.forEach((section) => observer.observe(section));

    return () => {
      isMounted = false;
      observer.disconnect();
    };
  }, []);

  async function copyCommand() {
    try {
      await navigator.clipboard.writeText(commands[commandTab].command);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  }

  function closeMenu() {
    setMenuOpen(false);
  }

  return (
    <div className="site-shell">
      <header className="site-header">
        <a className="brand-lockup" href="#overview" onClick={closeMenu} aria-label="SiftMail home">
          <EnvelopeMark />
          <span>SiftMail<span className="brand-period">.</span></span>
        </a>
        <button className="menu-toggle" type="button" aria-expanded={menuOpen} aria-label={menuOpen ? "Close navigation" : "Open navigation"} onClick={() => setMenuOpen(!menuOpen)}>
          <span /><span />
        </button>
        <nav className={menuOpen ? "main-nav nav-open" : "main-nav"} aria-label="Main navigation">
          {[
            ["overview", "Overview"],
            ["data", "Dataset"],
            ["method", "Workflow"],
            ["results", "Evaluation"],
            ["run", "Run locally"],
          ].map(([id, label]) => (
            <a key={id} className={activeSection === id ? "nav-link nav-active" : "nav-link"} href={`#${id}`} onClick={closeMenu}>{label}</a>
          ))}
        </nav>
        <a className="header-cta" href="#run">Open the project <ArrowIcon /></a>
      </header>

      <main>
        <section className="hero" id="overview">
          <div className="hero-grain" aria-hidden="true" />
          <div className="hero-inner">
            <div className="hero-copy">
              <h1>SiftMail<span className="hero-period">.</span></h1>
              <h2>Find the signal in every message.</h2>
              <p className="hero-description">A reproducible spam detector built from real public email, with every step from raw MIME to measured model made visible.</p>
              <div className="hero-actions">
                <a className="button-primary" href="#method">Explore the workflow <ArrowIcon /></a>
                <a className="button-quiet" href="#run">Start locally <span>01</span></a>
              </div>
            </div>
            <HeroSignal />
          </div>
        </section>

        <section className="intro-section reveal-section" id="intro">
          <div className="section-kicker"><span>01</span> THE PROJECT</div>
          <div className="intro-main">
            <h2>Not a black box.<br /><em>A build you can follow.</em></h2>
            <p>Parse actual email messages, audit what is in the corpus, compare two text-classification baselines, then inspect the held-out results. The saved model powers a small Streamlit inbox checker.</p>
          </div>
          <div className="capability-line">
            <span>EMAIL MIME PARSING</span><i />
            <span>LEAKAGE-AWARE SPLITS</span><i />
            <span>MODEL COMPARISON</span><i />
            <span>REPRODUCIBLE INFERENCE</span>
          </div>
        </section>

        <section className="dataset-section reveal-section" id="data">
          <div className="dataset-copy">
            <div className="section-kicker section-kicker-light"><span>02</span> THE SOURCE</div>
            <h2>Real email.<br /><em>Not SMS.</em></h2>
            <p>The project downloads the <strong>Apache SpamAssassin Public Mail Corpus</strong> directly from its official archive. The selected 2003 archives contain ham and spam email messages with their MIME headers intact.</p>
            <a className="source-link" href="https://spamassassin.apache.org/old/publiccorpus/readme.html" target="_blank" rel="noreferrer">Read the corpus notes <ArrowIcon /></a>
            <p className="dataset-caveat">This is a historical research corpus, not a modern inbox sample. The source explicitly warns against sending its messages into live email systems.</p>
          </div>
          <div className="dataset-figure">
            <div className="archive-heading"><span>SELECTED ARCHIVES</span><span>DOCUMENTED SOURCE COUNTS</span></div>
            <div className="archive-row">
              <div><span className="archive-name">easy_ham</span><span className="archive-file">20030228_easy_ham.tar.bz2</span></div>
              <strong>2,500</strong>
              <div className="archive-bar"><span className="ham-bar" /></div>
            </div>
            <div className="archive-row">
              <div><span className="archive-name">spam</span><span className="archive-file">20030228_spam.tar.bz2</span></div>
              <strong>500</strong>
              <div className="archive-bar"><span className="spam-bar" /></div>
            </div>
            <div className="archive-footer"><span>Ham</span><span>Spam</span><span>Counts as described by the corpus README; cleaning can reduce usable rows.</span></div>
            <div className="source-note"><span className="source-note-mark">i</span><p>Labels come from the archive folders. Exact duplicate messages are removed; conflicting duplicate text is excluded before splitting.</p></div>
          </div>
        </section>

        <section className="workflow-section reveal-section" id="method">
          <div className="section-kicker"><span>03</span> THE METHOD</div>
          <div className="section-heading-row">
            <div><h2>One pipeline.<br /><em>Two baselines.</em></h2></div>
            <p>Text vectorization is fitted only on training data. A validation split chooses the model; the test split stays untouched until final evaluation.</p>
          </div>
          <div className="workflow-list">
            {[
              ["01", "Collect", "Download two labeled email archives from the Apache source."],
              ["02", "Parse + audit", "Read MIME safely; normalize labels, empty text, and duplicates."],
              ["03", "Explore", "Plot class balance, message lengths, and frequent terms in the notebook."],
              ["04", "Train", "Compare Multinomial Naive Bayes with Logistic Regression in TF-IDF pipelines."],
              ["05", "Evaluate", "Select on validation spam F1; report precision, recall, F1, and confusion matrix on test."],
            ].map(([number, title, description]) => (
              <div className="workflow-row" key={number}>
                <span className="workflow-number">{number}</span>
                <h3>{title}</h3>
                <p>{description}</p>
                <ArrowIcon />
              </div>
            ))}
          </div>
          <div className="workflow-footnote"><span className="footnote-dot" /> Stratified, reproducible split &middot; fixed random seed &middot; no test-set model selection</div>
        </section>

        <section className="results-section reveal-section" id="results">
          <div className="section-kicker section-kicker-light"><span>04</span> THE EVIDENCE</div>
          <div className="section-heading-row results-heading">
            <div><h2>Scores come<br /><em>from a run.</em></h2></div>
            <p>No benchmark numbers are hardcoded here. Run the training workflow and this page will read the generated evaluation report.</p>
          </div>
          {report ? (
            <MetricTable report={report} />
          ) : (
            <div className="report-empty">
              <div className="empty-orbit"><span /><i /></div>
              <div><span className="eyebrow">NO GENERATED REPORT YET</span><p>Run <code>python train.py</code> after setup. Real validation and test metrics will appear here; no placeholder results are shown.</p><a href="#run">Go to setup <ArrowIcon /></a></div>
            </div>
          )}
          <p className="evaluation-caveat">A strong score on this older corpus does not establish performance on current, real-world email. Validate on recent, representative data before any operational use.</p>
        </section>

        <section className="run-section reveal-section" id="run">
          <div className="section-kicker"><span>05</span> RUN IT YOURSELF</div>
          <div className="section-heading-row run-heading">
            <div><h2>From source to<br /><em>working model.</em></h2></div>
            <p>Python handles parsing, training, evaluation, and prediction. The Streamlit app loads the artifact created by the training script.</p>
          </div>
          <div className="quickstart">
            <div className="quickstart-tabs" role="tablist" aria-label="Quick start commands">
              {(Object.keys(commands) as CommandTab[]).map((key) => (
                <button key={key} id={`tab-${key}`} type="button" role="tab" aria-selected={commandTab === key} aria-controls="command-panel" className={commandTab === key ? "quickstart-tab tab-active" : "quickstart-tab"} onClick={() => { setCommandTab(key); setCopied(false); }}>{commands[key].label}</button>
              ))}
            </div>
            <div className="command-panel" id="command-panel" role="tabpanel" aria-labelledby={`tab-${commandTab}`}>
              <span className="terminal-prompt">$</span>
              <code>{commands[commandTab].command}</code>
              <button type="button" className="copy-button" onClick={copyCommand} aria-label="Copy command">{copied ? "Copied" : "Copy"}<span>{copied ? "OK" : ">"}</span></button>
            </div>
            <p className="command-note">{commands[commandTab].note}</p>
          </div>

          <div className="setup-grid">
          <div className="setup-step"><span className="setup-index">01 / INSTALL</span><code>python -m venv .venv<br />source .venv/bin/activate<br />pip install -r requirements.txt</code><p>On Windows, activate with <code>.venv\Scripts\activate</code>.</p></div>
            <div className="setup-step"><span className="setup-index">02 / TRAIN</span><code>python train.py</code><p>Downloads the source archives into <code>data/raw/</code> and builds the saved pipeline.</p></div>
            <div className="setup-step"><span className="setup-index">03 / EXPLORE</span><code>streamlit run app.py</code><p>Enter a subject and email body. Adjust the spam threshold and inspect the score.</p></div>
          </div>

          <div className="project-files">
            <div><span className="eyebrow">PROJECT FILES</span><p>Small, separate modules. No hidden dataset or pretrained artifact.</p></div>
            <pre aria-label="Project folder structure"><code>{`email-spam-detection/
-- app.py                 # Streamlit prediction dashboard
-- train.py               # Reproducible training entry point
-- .streamlit/config.toml # Light theme config (no secrets)
-- spam_detection/
|   +-- config.py          # Paths, palette + reproducible settings
|   +-- data.py            # Download, MIME parsing, cleaning, audit
|   +-- features.py        # TF-IDF pipelines + tuning grid
|   +-- predict.py         # Input checks, threshold, inference
|   +-- train.py           # Split, tune, calibrate, evaluate, save
-- notebooks/
|   +-- 01_email_spam_eda.ipynb
-- tests/
|   +-- test_app.py        # End-to-end dashboard smoke test
|   +-- test_data.py
|   +-- test_prediction.py
|   +-- test_training.py
-- data/raw/              # Downloaded archives (not committed)
-- models/                # Trained artifact + metadata (not committed)
-- reports/               # Measured metrics + confusion matrix`}</code></pre>
          </div>
        </section>
      </main>

      <footer className="site-footer">
        <a className="brand-lockup footer-brand" href="#overview"><EnvelopeMark /><span>SiftMail<span className="brand-period">.</span></span></a>
        <p>Built for learning. Not a production mail filter.</p>
        <a href="https://spamassassin.apache.org/old/publiccorpus/" target="_blank" rel="noreferrer">Dataset source <ArrowIcon /></a>
        <span className="footer-year">PYTHON / SCIKIT-LEARN / STREAMLIT</span>
      </footer>
    </div>
  );
}