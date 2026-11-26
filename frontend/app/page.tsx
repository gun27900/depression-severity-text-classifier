"use client";

import { useMemo, useState } from "react";

type NavPage = "Analyze" | "Model Insights" | "How It Works";
type Feature = { feature: string; tfidf: number; coefficient: number; contribution: number };
type ScoreItem = { label: string; display_label: string; score: number };
type PredictResult = {
  top_label: string;
  top_display_label: string;
  top_score: number;
  second_label: string;
  second_display_label: string;
  second_score: number;
  margin: number;
  clarity: "uncertain" | "relatively_clear" | "clearer";
  uncertain: boolean;
  scores: ScoreItem[];
  explanation: { supporting: Feature[]; opposing: Feature[] };
};

const examples: Record<string, string> = {
  "Choose an example": "",
  "Neutral daily-life text":
    "Today was a normal day. I went to class, finished my work, and talked with my friends.",
  "Mild negative mood":
    "I have been feeling a little sad lately, but I can still do my daily activities.",
  "Daily-life impact":
    "For the past few weeks, I have lost interest in things I used to enjoy and it is becoming difficult to focus on my work.",
  "High-risk language example":
    "I feel completely hopeless and I keep thinking that life is not worth living.",
};

const classMeta: Record<string, { subtitle: string; color: string }> = {
  Minimal: { subtitle: "lowest dataset label", color: "#10a37f" },
  Mild: { subtitle: "mild dataset label", color: "#5b7cfa" },
  Moderate: { subtitle: "moderate dataset label", color: "#d98900" },
  Severe: { subtitle: "highest dataset label", color: "#d85a66" },
};

const distribution = [
  { label: "Minimal", count: 2568, share: 72.67 },
  { label: "Mild", count: 290, share: 8.21 },
  { label: "Moderate", count: 394, share: 11.15 },
  { label: "Severe", count: 282, share: 7.98 },
];

const modelComparison = [
  { name: "Dummy Majority (Baseline)", accuracy: 72.70, macroF1: 21.05 },
  { name: "BoW + Logistic Regression", accuracy: 69.73, macroF1: 39.73 },
  { name: "BoW + Balanced LR", accuracy: 67.19, macroF1: 42.27 },
  { name: "BoW Bigram + Balanced LR", accuracy: 71.99, macroF1: 41.34 },
  { name: "TF-IDF Bigram + Balanced LR", accuracy: 70.58, macroF1: 45.60 },
];

function pct(value: number) {
  return `${(value * 100).toFixed(1)}%`;
}

function clarityTitle(value: PredictResult["clarity"]) {
  if (value === "uncertain") return "Uncertain";
  if (value === "clearer") return "Clearer prediction";
  return "Relatively clear";
}

export default function Home() {
  const [page, setPage] = useState<NavPage>("Analyze");
  const [selectedExample, setSelectedExample] = useState("Choose an example");
  const [text, setText] = useState("");
  const [result, setResult] = useState<PredictResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [resultTab, setResultTab] = useState<"score" | "why">("score");

  const scoreMap = useMemo(() => {
    const map = new Map<string, number>();
    result?.scores.forEach((item) => map.set(item.display_label, item.score));
    return map;
  }, [result]);

  function chooseExample(name: string) {
    setSelectedExample(name);
    setText(examples[name] ?? "");
    setResult(null);
    setError("");
  }

  function clearAll() {
    setText("");
    setSelectedExample("Choose an example");
    setResult(null);
    setError("");
    setResultTab("score");
  }

  async function analyze() {
    if (!text.trim()) {
      setError("Please enter English text before analyzing.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: text.trim() }),
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload?.detail ?? "Prediction request failed");
      setResult(payload);
      setResultTab("score");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to analyze the text.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="app-shell">
      <aside className="sidebar">
        <div>
          <div className="brand-mark">SC</div>
          <div className="brand-title">Severity Classifier</div>
          <div className="brand-subtitle">NLP • Machine Learning • Explainable AI</div>
        </div>

        <nav className="side-nav" aria-label="Main navigation">
          {(["Analyze", "Model Insights", "How It Works"] as NavPage[]).map((item) => (
            <button
              className={page === item ? "nav-item active" : "nav-item"}
              key={item}
              onClick={() => setPage(item)}
            >
              <span className="nav-dot" />
              {item}
            </button>
          ))}
        </nav>

        <div className="sidebar-meta">
          <Meta label="Model" value="TF-IDF + Balanced Logistic Regression" />
          <Meta label="Language" value="English" />
          <Meta label="Version" value="Portfolio v3.0" />
          <Meta label="Runtime" value="Next.js + FastAPI" />
        </div>
      </aside>

      <section className="content">
        {page === "Analyze" && (
          <>
            <Hero
              kicker="Interactive NLP application"
              title={<>Depression Severity<br />Text Classifier</>}
              description="Explore how an explainable machine-learning model classifies English text into four dataset labels, reports how clearly the classes are separated, and shows which TF-IDF features influenced the result."
            />

            <div className="chips">
              <Chip>TF-IDF</Chip>
              <Chip>Unigram + Bigram</Chip>
              <Chip>Balanced Logistic Regression</Chip>
              <Chip>Explainable ML</Chip>
              <Chip>FastAPI</Chip>
            </div>

            <div className="notice">
              <b>Educational use only.</b> This application analyzes text patterns with machine learning. It is not a medical diagnosis or clinical-risk assessment tool.
            </div>

            <section className="section-block">
              <div className="section-kicker">Analyze</div>
              <h2>Analyze an English text</h2>
              <p className="section-copy">Enter or select an example to view class scores, prediction clarity and model explanation.</p>

              <label className="field-label" htmlFor="example">Example</label>
              <select id="example" value={selectedExample} onChange={(e) => chooseExample(e.target.value)}>
                {Object.keys(examples).map((name) => <option key={name}>{name}</option>)}
              </select>

              <label className="field-label" htmlFor="text">English text</label>
              <textarea
                id="text"
                value={text}
                onChange={(e) => setText(e.target.value)}
                placeholder="Type or paste English text here..."
                maxLength={5000}
              />
              <div className="helper-row">
                <span>{text.length} characters • English text only</span>
                <span>Text is sent to the API only when you press Analyze</span>
              </div>

              <div className="action-row">
                <button className="button secondary" onClick={clearAll}>Clear</button>
                <button className="button primary" onClick={analyze} disabled={loading}>
                  {loading ? "Analyzing..." : "Analyze text"}
                </button>
              </div>
              {error && <div className="error-box">{error}</div>}
            </section>

            {result && (
              <section className="result-section">
                <div className="section-kicker">Result</div>
                <h2>Analysis result</h2>

                <div className="result-grid">
                  <div className={result.uncertain ? "result-card uncertain" : "result-card"}>
                    <div className="status-pill">{clarityTitle(result.clarity)}</div>
                    <div className="result-label">{result.top_display_label}</div>
                    <p>
                      Highest model score is <b>{pct(result.top_score)}</b>. The top-two margin is <b>{pct(result.margin)}</b>.
                      {result.uncertain
                        ? " The classes are not separated enough for the demo to present the result as clear."
                        : " The leading class is separated from the alternatives more clearly under the demo rule."}
                    </p>
                  </div>
                  <KpiCard label="Highest model score" value={pct(result.top_score)} note="Highest score among the four model classes" />
                  <KpiCard label="Top-two margin" value={pct(result.margin)} note="Difference between the first and second scores" />
                </div>

                <h3>Class scores</h3>
                <div className="score-grid">
                  {["Minimal", "Mild", "Moderate", "Severe"].map((label) => {
                    const score = scoreMap.get(label) ?? 0;
                    const meta = classMeta[label];
                    return (
                      <div className="score-card" key={label}>
                        <div className="score-name">{label}</div>
                        <div className="score-value">{pct(score)}</div>
                        <div className="score-subtitle">{meta.subtitle}</div>
                        <div className="progress-track">
                          <div className="progress-fill" style={{ width: `${score * 100}%`, background: meta.color }} />
                        </div>
                      </div>
                    );
                  })}
                </div>

                <div className="tabs">
                  <button className={resultTab === "score" ? "tab active" : "tab"} onClick={() => setResultTab("score")}>Score interpretation</button>
                  <button className={resultTab === "why" ? "tab active" : "tab"} onClick={() => setResultTab("why")}>Why this result?</button>
                </div>

                {resultTab === "score" ? (
                  <div className="tab-panel">
                    <h3>How to read this result</h3>
                    <p>
                      The model assigned the highest score to <b>{result.top_display_label}</b> at <b>{pct(result.top_score)}</b>.
                      The second-highest class is <b>{result.second_display_label}</b> at <b>{pct(result.second_score)}</b>, producing a margin of <b>{pct(result.margin)}</b>.
                    </p>
                    <div className="info-box">
                      Model scores compare labels inside this trained classifier. They are not probabilities of illness and the clarity rules are demo rules, not clinical thresholds.
                    </div>
                  </div>
                ) : (
                  <div className="tab-panel">
                    <h3>Features supporting {result.top_display_label}</h3>
                    <p className="section-copy">These features had positive local contribution to the linear score of the highest-scoring class.</p>
                    <FeatureList items={result.explanation.supporting} positive />

                    <details className="details-box">
                      <summary>Features reducing the {result.top_display_label} score</summary>
                      <FeatureList items={result.explanation.opposing} positive={false} />
                    </details>

                    <div className="warning-box">
                      Feature contribution = TF-IDF value × Logistic Regression coefficient. It explains the model calculation only and is not medical evidence.
                    </div>
                  </div>
                )}
              </section>
            )}
          </>
        )}

        {page === "Model Insights" && <ModelInsights />}
        {page === "How It Works" && <HowItWorks />}

        <footer>Educational NLP portfolio project • Next.js + FastAPI • Model output is not a medical diagnosis</footer>
      </section>
    </main>
  );
}

function Meta({ label, value }: { label: string; value: string }) {
  return <div className="meta-item"><span>{label}</span><b>{value}</b></div>;
}

function Hero({ kicker, title, description }: { kicker: string; title: React.ReactNode; description: string }) {
  return <header className="hero"><div className="hero-kicker">{kicker}</div><h1>{title}</h1><p>{description}</p></header>;
}

function Chip({ children }: { children: React.ReactNode }) {
  return <span className="chip">{children}</span>;
}

function KpiCard({ label, value, note }: { label: string; value: string; note: string }) {
  return <div className="kpi-card"><span>{label}</span><strong>{value}</strong><p>{note}</p></div>;
}

function FeatureList({ items, positive }: { items: Feature[]; positive: boolean }) {
  if (!items.length) return <div className="empty-state">No active features were available for this direction.</div>;
  return (
    <div className="feature-list">
      {items.map((item) => (
        <div className="feature-row" key={`${item.feature}-${item.contribution}`}>
          <b>{item.feature}</b>
          <span className={positive ? "feature-positive" : "feature-negative"}>{item.contribution > 0 ? "+" : ""}{item.contribution.toFixed(4)}</span>
        </div>
      ))}
    </div>
  );
}

function ModelInsights() {
  const maxDistribution = Math.max(...distribution.map((item) => item.count));

  return (
    <>
      <Hero
        kicker="Evaluation & evidence"
        title="Model Insights"
        description="Key evidence behind the deployed model: dataset distribution, model comparison and holdout performance."
      />

      <div className="kpi-grid four">
        <KpiCard label="Clean records" value="3,534" note="After data cleaning and duplicate removal" />
        <KpiCard label="Minimal share" value="72.67%" note="Largest class in the cleaned dataset" />
        <KpiCard label="Holdout Accuracy" value="70.58%" note="Final holdout test" />
        <KpiCard label="Holdout Macro F1" value="45.60%" note="Primary comparison metric" />
      </div>

      <div className="info-box">
        <b>Why report both Accuracy and Macro F1?</b> Accuracy shows the overall proportion of correct predictions,
        while Macro F1 gives equal importance to all four classes. The Dummy baseline reaches 72.70% Accuracy
        by predicting the dominant class, but only 21.05% Macro F1.
      </div>

      <div className="two-column insights-top">
        <section className="panel-card">
          <h2>Dataset distribution</h2>
          <div className="bar-list">
            {distribution.map((item) => (
              <div className="bar-row" key={item.label}>
                <div className="bar-meta">
                  <b>{item.label}</b>
                  <span>{item.count.toLocaleString()} • {item.share.toFixed(2)}%</span>
                </div>
                <div className="bar-track">
                  <div className="bar-fill" style={{ width: `${(item.count / maxDistribution) * 100}%` }} />
                </div>
              </div>
            ))}
          </div>
        </section>

        <section className="panel-card">
          <h2>Selected method</h2>
          <p><b>TF-IDF (Unigram + Bigram)</b><br />Balanced Logistic Regression</p>
          <p>
            This method produced the highest Macro F1 among the five compared approaches while remaining
            lightweight and directly explainable through Logistic Regression coefficients.
          </p>
          <div className="info-box compact">
            Additional validation: 5-Fold Stratified CV Macro F1 ≈ 44.24%.
          </div>
        </section>
      </div>

      <section className="panel-card section-card">
        <h2>Model comparison</h2>
        <div style={{ overflowX: "auto" }}>
          <table style={{ width: "100%", borderCollapse: "collapse" }}>
            <thead>
              <tr>
                <th style={{ textAlign: "left", padding: "12px 10px" }}>Method</th>
                <th style={{ textAlign: "right", padding: "12px 10px" }}>Accuracy</th>
                <th style={{ textAlign: "right", padding: "12px 10px" }}>Macro F1</th>
              </tr>
            </thead>
            <tbody>
              {modelComparison.map((item) => {
                const selected = item.name === "TF-IDF Bigram + Balanced LR";
                return (
                  <tr key={item.name} style={selected ? { fontWeight: 700 } : undefined}>
                    <td style={{ padding: "12px 10px", borderTop: "1px solid rgba(15, 23, 42, 0.12)" }}>
                      {item.name}{selected ? "  ← Selected" : ""}
                    </td>
                    <td style={{ textAlign: "right", padding: "12px 10px", borderTop: "1px solid rgba(15, 23, 42, 0.12)" }}>
                      {item.accuracy.toFixed(2)}%
                    </td>
                    <td style={{ textAlign: "right", padding: "12px 10px", borderTop: "1px solid rgba(15, 23, 42, 0.12)" }}>
                      {item.macroF1.toFixed(2)}%
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <div className="info-box compact">
          Accuracy is still reported, but Macro F1 is used as the main comparison metric because the project
          evaluates performance across all four classes, not only overall correctness.
        </div>
      </section>

      <div className="two-column confusion-wrap">
        <section className="panel-card">
          <h2>Holdout confusion matrix</h2>
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            className="confusion-image"
            src="/confusion-matrix.png"
            alt="Normalized holdout confusion matrix"
          />
        </section>

        <section className="panel-stack">
          <div className="panel-card">
            <h3>What the matrix tells us</h3>
            <p>
              Minimal is separated most reliably. Mild remains the hardest class, while Moderate and Severe
              still show confusion with Minimal.
            </p>
          </div>

          <div className="panel-card">
            <h3>Known model limitations</h3>
            <p>
              The dataset contains about 3,500 cleaned records, the class distribution is uneven, and TF-IDF
              has limited ability to understand deeper context such as sarcasm or complex language.
            </p>
          </div>
        </section>
      </div>
    </>
  );
}

function HowItWorks() {
  const pipeline = [
    ["01", "Text input", "The user submits English text from the Analyze page."],
    ["02", "TfidfVectorizer", "The text is tokenized into unigrams and bigrams, then transformed into TF-IDF numerical features."],
    ["03", "Balanced Logistic Regression", "The trained classifier calculates a score for Minimal, Mild, Moderate and Severe."],
    ["04", "Result", "The highest-scoring class is shown together with all four class scores."],
    ["05", "Explanation", "The interface can also show prediction clarity and which active text features influenced the selected class score."],
  ];

  return (
    <>
      <Hero
        kicker="System design"
        title="How It Works"
        description="A concise view of the prediction flow and the technologies used in the deployed application."
      />

      <h2>Prediction pipeline</h2>
      <div className="process-grid">
        {pipeline.map(([num, title, text]) => (
          <div className="process-card" key={num}>
            <span>{num}</span>
            <h3>{title}</h3>
            <p>{text}</p>
          </div>
        ))}
      </div>

      <h2>Web architecture</h2>
      <div className="three-column">
        <InfoCard kicker="Frontend" title="Next.js + TypeScript">
          Receives user input and displays the prediction result.
        </InfoCard>
        <InfoCard kicker="Backend" title="FastAPI + Python">
          Receives the request, loads the trained model and returns prediction data through the API.
        </InfoCard>
        <InfoCard kicker="Machine Learning" title="scikit-learn">
          Runs the saved TF-IDF + Balanced Logistic Regression pipeline.
        </InfoCard>
      </div>

      <div className="info-box">
        The model is not trained again when Analyze is pressed. After model selection, the deployment pipeline
        was trained with all 3,534 cleaned records and saved for inference.
      </div>

      <h2>About this project</h2>
      <div className="two-column about-tech">
        <section className="panel-card">
          <h3>Project profile</h3>
          <p><b>The Use of Artificial Intelligence for Classifying Depression Severity Levels from Text</b></p>
          <p>
            An end-to-end Computer Science project covering data preparation, text representation,
            model comparison, evaluation, API integration and full-stack deployment.
          </p>
          <div className="chips">
            <Chip>Python</Chip>
            <Chip>scikit-learn</Chip>
            <Chip>FastAPI</Chip>
            <Chip>Next.js</Chip>
            <Chip>TypeScript</Chip>
            <Chip>Vercel</Chip>
          </div>
        </section>

        <section className="panel-card">
          <h3>Responsible-use boundary</h3>
          <p>
            The application classifies English text into four labels from the dataset. It is an educational
            NLP / Machine Learning prototype and is not a medical diagnostic tool.
          </p>
          <p>
            Model scores compare classes inside the trained classifier and should not be interpreted as
            probabilities of illness.
          </p>
        </section>
      </div>
    </>
  );
}

function InfoCard({ kicker, title, children }: { kicker: string; title: string; children: React.ReactNode }) {
  return <div className="info-card"><span>{kicker}</span><h3>{title}</h3><p>{children}</p></div>;
}
