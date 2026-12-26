type Checkpoint = {
  label: string;
  mae: number;
  within20: number;
  within30: number;
  matches: number;
};

type Target = {
  label: string;
  requirement: string;
  observed: string;
  met: boolean;
};

const checkpoints: Checkpoint[] = [
  { label: "After 6 overs", mae: 21.2515, within20: 55.78, within30: 76.18, matches: 1142 },
  { label: "After 10 overs", mae: 15.948, within20: 70.56, within30: 86.91, matches: 1138 },
  { label: "After 15 overs", mae: 10.1214, within20: 88.91, within30: 98.27, matches: 1100 },
  { label: "After 18 overs", mae: 5.7484, within20: 99.34, within30: 100, matches: 1067 },
];

const targets: Target[] = [
  {
    label: "10-over point forecast",
    requirement: "≥90% within ±30 runs",
    observed: "86.91%",
    met: false,
  },
  {
    label: "15-over point forecast",
    requirement: "≥90% within ±20 runs",
    observed: "88.91%",
    met: false,
  },
  {
    label: "18-over point forecast",
    requirement: "≥90% within ±20 runs",
    observed: "99.34%",
    met: true,
  },
  {
    label: "Nominal 90% interval",
    requirement: "88%–92% empirical coverage",
    observed: "88.28%",
    met: true,
  },
];

const stages = [
  { label: "Powerplay", mae: 26.6177, within20: 47.5, within30: 64.64 },
  { label: "Middle overs", mae: 15.4178, within20: 71.76, within30: 87.68 },
  { label: "Death overs", mae: 6.1889, within20: 96.6, within30: 99.64 },
];

function pct(value: number) {
  return `${value.toFixed(2)}%`;
}

export default function DashboardPage() {
  return (
    <main className="dashboard-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">CI</div>
          <div className="brand-copy">
            <strong>Cricket Intelligence</strong>
            <span>Historical T20 model research</span>
          </div>
        </div>
        <div className="topbar-actions">
          <a className="soft-pill" href="/runtime">Runtime</a>
          <a className="soft-pill" href="/predict/manual">Try a prediction</a>
          <a className="soft-pill" href="/predict">Live matches</a>
          <span className="status-pill online">
            <span className="status-dot" />
            Final holdout complete
          </span>
        </div>
      </header>

      <section className="hero">
        <div className="hero-main">
          <p className="eyebrow">One-shot historical evaluation</p>
          <h1>Measure the model. Keep the uncertainty visible.</h1>
          <p className="hero-description">
            This dashboard reports the frozen T20 model on its preregistered 1,142-match
            chronological holdout. The holdout has been opened once, so these results are
            historical evidence—not a dataset for further model selection.
          </p>
          <div className="format-row">
            <span className="format-pill active">T20 · Final historical benchmark</span>
            <span className="format-pill">ODI · Production integrated</span>
            <span className="format-pill">Test · Production integrated</span>
          </div>
        </div>

        <aside className="hero-side">
          <div>
            <p className="eyebrow">Frozen evidence</p>
            <h2>Evaluation identity</h2>
          </div>
          <div className="model-meta">
            <div className="model-row">
              <span>Model</span>
              <span>player-live Extra Trees v2</span>
            </div>
            <div className="model-row">
              <span>Features</span>
              <span>32 frozen features</span>
            </div>
            <div className="model-row">
              <span>Holdout dates</span>
              <span>03 Aug 2025 – 09 Sep 2026</span>
            </div>
            <div className="model-row">
              <span>Serving parity</span>
              <span>0.0 max feature delta</span>
            </div>
          </div>
        </aside>
      </section>

      <section className="kpi-grid" aria-label="Final historical benchmark summary">
        <div className="metric-card">
          <div className="metric-label">Final holdout</div>
          <div className="metric-value">1,142 matches</div>
          <div className="metric-note">133,011 archived feature rows</div>
        </div>
        <div className="metric-card">
          <div className="metric-label">Overall MAE</div>
          <div className="metric-value">16.74 runs</div>
          <div className="metric-note">RMSE 24.03 · R² 0.742</div>
        </div>
        <div className="metric-card">
          <div className="metric-label">Overall within ±20</div>
          <div className="metric-value">70.01%</div>
          <div className="metric-note">83.33% within ±30 runs</div>
        </div>
        <div className="metric-card">
          <div className="metric-label">90% interval coverage</div>
          <div className="metric-value">88.28%</div>
          <div className="metric-note">Target acceptance band: 88%–92%</div>
        </div>
      </section>

      <section className="workspace">
        <section className="panel">
          <div className="panel-heading">
            <div>
              <h2>Preregistered targets</h2>
              <p>Defined before final predictions were generated. Two passed and two missed.</p>
            </div>
            <span className="soft-pill">2 / 4 passed</span>
          </div>

          <div className="interval-stack">
            {targets.map((target) => (
              <div className="interval-card" key={target.label}>
                <div className="interval-head">
                  <span>{target.label}</span>
                  <strong>{target.met ? "PASSED" : "MISSED"}</strong>
                </div>
                <div className="model-row">
                  <span>Required</span>
                  <span>{target.requirement}</span>
                </div>
                <div className="model-row">
                  <span>Observed</span>
                  <span>{target.observed}</span>
                </div>
              </div>
            ))}
          </div>

          <div className="note-banner">
            A tolerance hit rate or interval-coverage rate is not generic score-prediction
            accuracy. Every result on this page keeps its run tolerance and innings checkpoint.
          </div>
        </section>

        <section className="result-card">
          <div className="result-heading">
            <div>
              <h2>Checkpoint performance</h2>
              <p>Prediction error falls as more of the innings becomes observed.</p>
            </div>
            <span className="soft-pill">Final holdout</span>
          </div>

          <div className="score-hero">
            <div>
              <div className="score-label">Overall mean absolute error</div>
              <div className="score-value">
                16.74<small>runs</small>
              </div>
            </div>
            <div className="confidence-orb">
              <div>
                <strong>88.28%</strong>
                <span>90% interval coverage</span>
              </div>
            </div>
          </div>

          <div className="interval-stack">
            {checkpoints.map((checkpoint) => (
              <div className="interval-card" key={checkpoint.label}>
                <div className="interval-head">
                  <span>{checkpoint.label}</span>
                  <strong>{pct(checkpoint.within20)} within ±20</strong>
                </div>
                <div className="interval-track" aria-hidden="true">
                  <div className="interval-fill" style={{ width: `${checkpoint.within20}%` }} />
                </div>
                <div className="insight-grid">
                  <div className="insight-box">
                    <span>MAE</span>
                    <strong>{checkpoint.mae.toFixed(2)} runs</strong>
                  </div>
                  <div className="insight-box">
                    <span>Within ±30</span>
                    <strong>{pct(checkpoint.within30)}</strong>
                  </div>
                  <div className="insight-box">
                    <span>Matches</span>
                    <strong>{checkpoint.matches.toLocaleString()}</strong>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </section>
      </section>

      <section className="workspace">
        <section className="panel">
          <div className="panel-heading">
            <div>
              <h2>Performance by innings phase</h2>
              <p>The independent holdout confirms that early innings are substantially harder.</p>
            </div>
          </div>
          <div className="interval-stack">
            {stages.map((stage) => (
              <div className="interval-card" key={stage.label}>
                <div className="interval-head">
                  <span>{stage.label}</span>
                  <strong>MAE {stage.mae.toFixed(2)}</strong>
                </div>
                <div className="interval-track" aria-hidden="true">
                  <div className="interval-fill" style={{ width: `${stage.within20}%` }} />
                </div>
                <div className="insight-grid">
                  <div className="insight-box">
                    <span>Within ±20</span>
                    <strong>{pct(stage.within20)}</strong>
                  </div>
                  <div className="insight-box">
                    <span>Within ±30</span>
                    <strong>{pct(stage.within30)}</strong>
                  </div>
                  <div className="insight-box">
                    <span>Interpretation</span>
                    <strong>{stage.label === "Powerplay" ? "Highest uncertainty" : stage.label === "Middle overs" ? "Moderate" : "Most predictable"}</strong>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </section>

        <section className="panel">
          <div className="panel-heading">
            <div>
              <h2>Research governance</h2>
              <p>Rules that keep the final benchmark meaningful after exposure.</p>
            </div>
            <span className="status-pill online"><span className="status-dot" />Locked</span>
          </div>

          <div className="model-meta">
            <div className="model-row">
              <span>Final model selection</span>
              <span>Closed</span>
            </div>
            <div className="model-row">
              <span>Reuse 1,142 matches for tuning</span>
              <span>Not allowed</span>
            </div>
            <div className="model-row">
              <span>Future T20 model</span>
              <span>Needs a new later holdout</span>
            </div>
            <div className="model-row">
              <span>Prediction evidence hash</span>
              <span>ea15dc21…447b3</span>
            </div>
          </div>

          <div className="note-banner">
            Final workflow run 34806102601 completed successfully. The result artifact and
            prediction hashes are preserved so this benchmark can be audited without rerunning
            or changing the frozen model.
          </div>
        </section>
      </section>
    </main>
  );
}
