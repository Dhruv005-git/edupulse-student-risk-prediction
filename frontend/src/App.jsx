
import { useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  BarChart3,
  BookOpen,
  CheckCircle2,
  GraduationCap,
  LoaderCircle,
  RotateCcw,
  ShieldCheck,
  Target,
  TrendingUp,
  Users,
} from "lucide-react";
import "./App.css";

const initialForm = {
  age: "17",
  Medu: "3",
  Fedu: "2",
  traveltime: "1",
  studytime: "3",
  failures: "0",
  absences: "2",
  schoolsup: "no",
  famsup: "yes",
  internet: "yes",
  higher: "yes",
};

const fields = [
  {
    name: "age",
    label: "Student age",
    type: "number",
    min: 15,
    max: 22,
  },
  {
    name: "Medu",
    label: "Mother's education",
    type: "select",
    options: [
      ["0", "None"],
      ["1", "Primary"],
      ["2", "5th–9th grade"],
      ["3", "Secondary"],
      ["4", "Higher education"],
    ],
  },
  {
    name: "Fedu",
    label: "Father's education",
    type: "select",
    options: [
      ["0", "None"],
      ["1", "Primary"],
      ["2", "5th–9th grade"],
      ["3", "Secondary"],
      ["4", "Higher education"],
    ],
  },
  {
    name: "traveltime",
    label: "Travel time to school",
    type: "select",
    options: [
      ["1", "< 15 minutes"],
      ["2", "15–30 minutes"],
      ["3", "30–60 minutes"],
      ["4", "> 60 minutes"],
    ],
  },
  {
    name: "studytime",
    label: "Weekly study time",
    type: "select",
    options: [
      ["1", "< 2 hours"],
      ["2", "2–5 hours"],
      ["3", "5–10 hours"],
      ["4", "> 10 hours"],
    ],
  },
  {
    name: "failures",
    label: "Past class failures",
    type: "number",
    min: 0,
    max: 4,
  },
  {
    name: "absences",
    label: "School absences",
    type: "number",
    min: 0,
    max: 93,
  },
  {
    name: "schoolsup",
    label: "Extra school support",
    type: "select",
    options: [
      ["no", "No"],
      ["yes", "Yes"],
    ],
  },
  {
    name: "famsup",
    label: "Family educational support",
    type: "select",
    options: [
      ["no", "No"],
      ["yes", "Yes"],
    ],
  },
  {
    name: "internet",
    label: "Internet access at home",
    type: "select",
    options: [
      ["no", "No"],
      ["yes", "Yes"],
    ],
  },
  {
    name: "higher",
    label: "Wants higher education",
    type: "select",
    options: [
      ["no", "No"],
      ["yes", "Yes"],
    ],
  },
];

const performanceMetrics = [
  {
    label: "Accuracy",
    value: "76.15%",
    description: "Overall correct predictions",
  },
  {
    label: "Precision",
    value: "33.33%",
    description: "Reliability of positive predictions",
  },
  {
    label: "Recall",
    value: "55.00%",
    description: "At-risk students detected",
  },
  {
    label: "F1-score",
    value: "41.51%",
    description: "Precision-recall balance",
  },
  {
    label: "ROC-AUC",
    value: "0.7709",
    description: "Ability to rank the two classes",
  },
];

const baselineMetrics = [
  {
    label: "Accuracy",
    value: "84.62%",
    description: "110 of 130 predictions correct",
  },
  {
    label: "Precision",
    value: "0.00%",
    description: "No positive predictions",
  },
  {
    label: "Recall",
    value: "0.00%",
    description: "No at-risk students detected",
  },
  {
    label: "F1-score",
    value: "0.00%",
    description: "No positive cases identified",
  },
];

const balancingResults = [
  {
    strategy: "Class weighting",
    threshold: "0.50",
    accuracy: "80.77%",
    precision: "42.31%",
    recall: "68.75%",
    f1: "52.38%",
    auc: "0.7479",
  },
  {
    strategy: "Random oversampling",
    threshold: "0.40",
    accuracy: "72.12%",
    precision: "32.43%",
    recall: "75.00%",
    f1: "45.28%",
    auc: "0.7429",
  },
];

function MetricGrid({ metrics }) {
  return (
    <div className="performance-grid">
      {metrics.map((metric) => (
        <div className="performance-card" key={metric.label}>
          <span>{metric.label}</span>
          <strong>{metric.value}</strong>
          <small>{metric.description}</small>
        </div>
      ))}
    </div>
  );
}

function ConfusionMatrix({ title, values, description }) {
  return (
    <div className="confusion-section">
      <h3>{title}</h3>
      <p>{description}</p>

      <div className="confusion-table-wrap">
        <table className="confusion-table">
          <thead>
            <tr>
              <th>Actual / Predicted</th>
              <th>Not at risk</th>
              <th>At risk</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th>Not at risk</th>
              <td className="correct-cell">{values[0][0]}</td>
              <td className="error-cell">{values[0][1]}</td>
            </tr>
            <tr>
              <th>At risk</th>
              <td className="error-cell">{values[1][0]}</td>
              <td className="correct-cell">{values[1][1]}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  );
}

export default function App() {
  const [form, setForm] = useState(initialForm);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [activeSection, setActiveSection] = useState("risk-prediction");

  function navigateTo(sectionId) {
    setActiveSection(sectionId);
    document.getElementById(sectionId)?.scrollIntoView({
      behavior: "smooth",
      block: "start",
    });
  }

  function updateField(name, value) {
    setForm((current) => ({
      ...current,
      [name]: value,
    }));
  }

  async function handleSubmit(event) {
    event.preventDefault();

    setLoading(true);
    setError("");
    setResult(null);

    const payload = { ...form };

    for (const field of fields) {
      if (field.type !== "number") continue;

      const value = Number(payload[field.name]);

      if (!Number.isFinite(value)) {
        setError(`Please enter a valid value for ${field.label}.`);
        setLoading(false);
        return;
      }

      if (
        (field.min !== undefined && value < field.min) ||
        (field.max !== undefined && value > field.max) ||
        !Number.isInteger(value)
      ) {
        setError(
          `${field.label} must be a whole number between ${field.min} and ${field.max}.`
        );
        setLoading(false);
        return;
      }

      payload[field.name] = value;
    }

    try {
      const response = await fetch("http://127.0.0.1:5000/predict", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(payload),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.error || "Prediction failed. Please try again."
        );
      }

      setResult(data);
    } catch (err) {
      setError(
        err.message === "Failed to fetch"
          ? "Could not connect to Flask. Make sure the backend is running on port 5000."
          : err.message
      );
    } finally {
      setLoading(false);
    }
  }

  function resetForm() {
    setForm({ ...initialForm });
    setResult(null);
    setError("");
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">
            <GraduationCap size={24} />
          </div>
          <div>
            <strong>EduPulse</strong>
            <span>ACADEMIC INTELLIGENCE</span>
          </div>
        </div>

        <div className="side-label">WORKSPACE</div>

        <button
          type="button"
          className={`nav-item ${activeSection === "risk-prediction" ? "active" : ""}`}
          onClick={() => navigateTo("risk-prediction")}
          style={{ width: "100%", border: 0, textAlign: "left", cursor: "pointer", font: "inherit" }}
        >
          <Activity size={18} />
          Risk prediction
        </button>

        <button
          type="button"
          className={`nav-item ${activeSection === "student-insights" ? "active" : ""}`}
          onClick={() => navigateTo("student-insights")}
          style={{ width: "100%", border: 0, textAlign: "left", cursor: "pointer", font: "inherit" }}
        >
          <Users size={18} />
          Student insights
        </button>

        <button
          type="button"
          className={`nav-item ${activeSection === "model-overview" ? "active" : ""}`}
          onClick={() => navigateTo("model-overview")}
          style={{ width: "100%", border: 0, textAlign: "left", cursor: "pointer", font: "inherit" }}
        >
          <BookOpen size={18} />
          Model overview
        </button>

        <div className="sidebar-bottom">
          <div className="sidebar-status">
            <span className="status-dot" />
            Local API
          </div>
          <p>Academic risk screening prototype</p>
          <span className="version">ML PROJECT · V1.0</span>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumb">
            Workspace <span>/</span> Risk prediction
          </div>
          <div className="topbar-badge">
            <span className="status-dot" />
            Development mode
          </div>
        </header>

        <section className="page-heading">
          <div className="eyebrow">STUDENT SUCCESS PLATFORM</div>
          <h1>Academic risk prediction</h1>
          <p>
            Analyze student indicators to identify who may benefit from
            additional academic support.
          </p>
        </section>

        <section className="stats-grid">
          <div className="stat-card">
            <div className="stat-icon purple">
              <GraduationCap size={20} />
            </div>
            <div>
              <span>Model type</span>
              <strong>Logistic Regression</strong>
              <small>Implemented from scratch</small>
            </div>
          </div>

          <div className="stat-card">
            <div className="stat-icon blue">
              <Activity size={20} />
            </div>
            <div>
              <span>Input features</span>
              <strong>11 indicators</strong>
              <small>Student academic profile</small>
            </div>
          </div>

          <div className="stat-card">
            <div className="stat-icon green">
              <ShieldCheck size={20} />
            </div>
            <div>
              <span>Decision threshold</span>
              <strong>50%</strong>
              <small>Selected using validation data</small>
            </div>
          </div>
        </section>

        <div id="risk-prediction" className="workspace-grid" style={{ scrollMarginTop: "24px" }}>
          <section className="panel form-panel">
            <div className="panel-heading">
              <div>
                <span className="section-kicker">STUDENT PROFILE</span>
                <h2>Enter student details</h2>
                <p>Complete all fields to run the prediction.</p>
              </div>
              <div className="heading-icon">
                <Users size={21} />
              </div>
            </div>

            <form onSubmit={handleSubmit}>
              <div className="form-grid">
                {fields.map((field) => (
                  <label className="field" key={field.name}>
                    <span>{field.label}</span>

                    {field.type === "select" ? (
                      <select
                        value={form[field.name]}
                        onChange={(event) =>
                          updateField(field.name, event.target.value)
                        }
                      >
                        {field.options.map(([value, label]) => (
                          <option key={value} value={value}>
                            {label}
                          </option>
                        ))}
                      </select>
                    ) : (
                      <input
                        type="number"
                        min={field.min}
                        max={field.max}
                        step="1"
                        required
                        value={form[field.name]}
                        onChange={(event) =>
                          updateField(field.name, event.target.value)
                        }
                      />
                    )}
                  </label>
                ))}
              </div>

              <div className="form-note">
                <AlertTriangle size={16} />
                Predictions are estimates, not definitive judgments about a
                student.
              </div>

              {error && (
                <div className="error-message" role="alert">
                  {error}
                </div>
              )}

              <div className="form-actions">
                <button
                  className="button-secondary"
                  type="button"
                  onClick={resetForm}
                >
                  <RotateCcw size={16} />
                  Reset
                </button>

                <button
                  className="button-primary"
                  type="submit"
                  disabled={loading}
                >
                  {loading ? (
                    <>
                      <LoaderCircle className="spin" size={17} />
                      Analyzing...
                    </>
                  ) : (
                    <>
                      Predict risk
                      <ArrowRight size={17} />
                    </>
                  )}
                </button>
              </div>
            </form>
          </section>

          <section className="panel result-panel">
            <div className="panel-heading">
              <div>
                <span className="section-kicker">MODEL OUTPUT</span>
                <h2>Prediction result</h2>
                <p>Your analysis will appear here.</p>
              </div>
              <div className="heading-icon">
                <Activity size={21} />
              </div>
            </div>

            {!result ? (
              <div className="empty-state">
                <div className="empty-illustration">
                  <Activity size={34} />
                </div>
                <h3>Ready to analyze</h3>
                <p>
                  Enter the student profile and select{" "}
                  <strong>Predict risk</strong> to see the model's output.
                </p>
                <div className="empty-check">
                  <CheckCircle2 size={16} />
                  Connected to the prediction workflow
                </div>
              </div>
            ) : (
              <div className="result-content">
                <div
                  className={`result-symbol ${
                    result.prediction === 1 ? "risk" : "safe"
                  }`}
                >
                  {result.prediction === 1 ? (
                    <AlertTriangle size={28} />
                  ) : (
                    <ShieldCheck size={28} />
                  )}
                </div>

                <span className="result-overline">
                  PREDICTED CATEGORY
                </span>

                <h3
                  className={
                    result.prediction === 1 ? "risk-text" : "safe-text"
                  }
                >
                  {result.risk_label}
                </h3>

                <p className="result-description">{result.message}</p>

                <div className="probability-card">
                  <div className="probability-header">
                    <span>Estimated risk probability</span>
                    <strong>
                      {(result.risk_probability * 100).toFixed(1)}%
                    </strong>
                  </div>

                  <div className="progress-track">
                    <div
                      className={`progress-fill ${
                        result.prediction === 1 ? "risk-fill" : ""
                      }`}
                      style={{
                        width: `${Math.min(
                          100,
                          Math.max(0, result.risk_probability * 100)
                        )}%`,
                      }}
                    />
                  </div>

                  <div className="probability-footer">
                    <span>0%</span>
                    <span>
                      Threshold: {(result.threshold * 100).toFixed(0)}%
                    </span>
                    <span>100%</span>
                  </div>
                </div>

                <div className="result-explanation">
                  <CheckCircle2 size={18} />
                  <p>
                    {result.prediction === 1
                      ? "Consider reviewing this student's circumstances and offering appropriate support."
                      : "Continue monitoring academic progress; this prediction does not rule out future difficulties."}
                  </p>
                </div>

                <button
                  className="button-secondary full-width"
                  onClick={resetForm}
                  type="button"
                >
                  <RotateCcw size={16} />
                  Run another prediction
                </button>
              </div>
            )}

            <div className="result-disclaimer">
              <ShieldCheck size={15} />
              Decision support only · Not a substitute for educator judgment
            </div>
          </section>
        </div>

        {/* Dataset-level student insights */}
        <section
          id="student-insights"
          className="panel performance-panel"
          style={{ scrollMarginTop: "24px" }}
        >
          <div className="panel-heading">
            <div>
              <span className="section-kicker">DATASET SNAPSHOT</span>
              <h2>Student insights</h2>
              <p>Overview of the 649 records in the Portuguese student dataset used for this prototype.</p>
            </div>
            <div className="heading-icon">
              <Users size={21} />
            </div>
          </div>

          <div className="performance-grid">
            <div className="performance-card">
              <span>Total records</span>
              <strong>649</strong>
              <small>Portuguese secondary-school students</small>
            </div>
            <div className="performance-card">
              <span>At risk</span>
              <strong>100 · 15.41%</strong>
              <small>Final grade G3 below 10</small>
            </div>
            <div className="performance-card">
              <span>Not at risk</span>
              <strong>549 · 84.59%</strong>
              <small>Final grade G3 of 10 or above</small>
            </div>
          </div>

          <div className="confusion-section">
            <h3>Class distribution</h3>
            <p>The dataset is imbalanced: most records belong to the not-at-risk class.</p>
            <div style={{ display: "grid", gap: "14px", marginTop: "18px" }}>
              <div>
                <div style={{ display: "flex", justifyContent: "space-between", gap: "12px", marginBottom: "6px" }}>
                  <strong>Not at risk</strong><span>549 (84.59%)</span>
                </div>
                <div style={{ height: "12px", background: "var(--border-color, #e5e7eb)", borderRadius: "999px", overflow: "hidden" }}>
                  <div style={{ width: "84.59%", height: "100%", background: "#6478d3", borderRadius: "999px" }} />
                </div>
              </div>
              <div>
                <div style={{ display: "flex", justifyContent: "space-between", gap: "12px", marginBottom: "6px" }}>
                  <strong>At risk</strong><span>100 (15.41%)</span>
                </div>
                <div style={{ height: "12px", background: "var(--border-color, #e5e7eb)", borderRadius: "999px", overflow: "hidden" }}>
                  <div style={{ width: "15.41%", height: "100%", background: "#d97757", borderRadius: "999px" }} />
                </div>
              </div>
            </div>
          </div>

          <div className="performance-note">
            <AlertTriangle size={19} />
            <div>
              <strong>How to interpret this snapshot</strong>
              <p>
                Because the at-risk class is the minority, accuracy alone can be misleading.
                The model evaluation below therefore includes precision, recall, F1-score,
                ROC-AUC, and a majority-class baseline. These dataset-level counts describe
                the source data; they are not statistics about the user’s own institution.
              </p>
            </div>
          </div>
        </section>

        {/* Model performance */}
        <section id="model-overview" className="panel performance-panel" style={{ scrollMarginTop: "24px" }}>
          <div className="panel-heading">
            <div>
              <span className="section-kicker">MODEL EVALUATION</span>
              <h2>Performance overview</h2>
              <p>
                Exploratory evaluation on 130 test samples previously inspected
                during development.
              </p>
            </div>
            <div className="heading-icon">
              <BarChart3 size={21} />
            </div>
          </div>

          <MetricGrid metrics={performanceMetrics} />

          <ConfusionMatrix
            title="Selected model: confusion matrix"
            description="Rows represent actual classes; columns represent predictions."
            values={[
              [88, 22],
              [9, 11],
            ]}
          />

          <div className="performance-note">
            <Target size={19} />
            <div>
              <strong>What these results tell us</strong>
              <p>
                The model correctly identified 11 of the 20 at-risk students.
                It missed 9 at-risk students and incorrectly flagged 22
                students who were not at risk. The 0.7709 ROC-AUC indicates
                useful class-ranking ability, but the precision and recall
                show that predictions still require careful review.
              </p>
            </div>
          </div>

          {/* Baseline comparison */}
          <div className="confusion-section">
            <h3>Majority-class baseline comparison</h3>
            <p>
              The baseline predicts every test student as not at risk. This
              simple strategy achieves higher accuracy because most students
              in the test set belong to that class.
            </p>
          </div>

          <MetricGrid metrics={baselineMetrics} />

          <ConfusionMatrix
            title="Baseline: confusion matrix"
            description="The baseline does not identify any at-risk students."
            values={[
              [110, 0],
              [20, 0],
            ]}
          />

          <div className="performance-note">
            <AlertTriangle size={19} />
            <div>
              <strong>Why accuracy alone is misleading</strong>
              <p>
                The baseline achieves 84.62% accuracy, compared with 76.15%
                for our model, but it misses all 20 at-risk students. The
                class-weighted model detects 11 of them. For an early-warning
                prototype, detecting at-risk students matters, although the
                model's false alarms also need to be considered.
              </p>
            </div>
          </div>

          {/* Balancing experiment */}
          <div className="confusion-section">
            <h3>Class imbalance experiment</h3>
            <p>
              Both approaches were evaluated on the same validation set.
              Oversampling was applied only to training data.
            </p>

            <div className="confusion-table-wrap">
              <table className="confusion-table">
                <thead>
                  <tr>
                    <th>Strategy</th>
                    <th>Threshold</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1-score</th>
                    <th>ROC-AUC</th>
                  </tr>
                </thead>
                <tbody>
                  {balancingResults.map((item) => (
                    <tr key={item.strategy}>
                      <th>{item.strategy}</th>
                      <td>{item.threshold}</td>
                      <td>{item.precision}</td>
                      <td>{item.recall}</td>
                      <td>{item.f1}</td>
                      <td>{item.auc}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="performance-note">
            <CheckCircle2 size={19} />
            <div>
              <strong>Selected approach: class weighting</strong>
              <p>
                Class weighting achieved the better validation F1-score
                (52.38% versus 45.28%) and precision (42.31% versus 32.43%).
                Random oversampling at threshold 0.40 achieved higher recall
                (75.00% versus 68.75%) but produced more false positives.
                We selected class weighting at threshold 0.50 for its better
                validation F1-score.
              </p>
            </div>
          </div>

          <div className="dataset-note">
            <TrendingUp size={17} />
            <span>
              Model: scratch-implemented, class-weighted Logistic Regression.
              Threshold: 0.50. Dataset: Portuguese secondary-school students.
              Test metrics are exploratory because this test set has already
              been inspected during development. Performance on Indian
              university students has not been established. This prototype
              should support, not replace, educator judgment.
            </span>
          </div>
        </section>

        <footer className="page-footer">
          <span>EduPulse · Student Academic Risk Prediction System</span>
          <span>Built with React, Flask & NumPy</span>
        </footer>
      </main>
    </div>
  );
}
