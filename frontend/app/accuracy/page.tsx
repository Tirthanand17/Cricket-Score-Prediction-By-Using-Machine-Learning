type Checkpoint = {
  label: string;
  mae: number;
  within20?: number;
  within30?: number;
  r2?: number;
  matches: number;
};

const t20: Checkpoint[] = [
  { label: "6 overs", mae: 21.25, within20: 55.78, within30: 76.18, matches: 1142 },
  { label: "10 overs", mae: 15.95, within20: 70.56, within30: 86.91, matches: 1138 },
  { label: "15 overs", mae: 10.12, within20: 88.91, within30: 98.27, matches: 1100 },
  { label: "18 overs", mae: 5.75, within20: 99.34, within30: 100, matches: 1067 },
];

const odi: Checkpoint[] = [
  { label: "10 overs", mae: 43.55, within20: 30.11, within30: 46.24, r2: 0.33, matches: 279 },
  { label: "20 overs", mae: 34.99, within20: 37.99, within30: 51.25, r2: 0.58, matches: 279 },
  { label: "30 overs", mae: 25.07, within20: 46.89, within30: 65.93, r2: 0.76, matches: 273 },
  { label: "40 overs", mae: 17.02, within20: 67.72, within30: 82.28, r2: 0.88, matches: 254 },
  { label: "45 overs", mae: 10.82, within20: 86.50, within30: 96.20, r2: 0.95, matches: 237 },
];

const test: Checkpoint[] = [
  { label: "20 overs", mae: 92.10, r2: 0.38, matches: 91 },
  { label: "40 overs", mae: 73.39, r2: 0.57, matches: 87 },
  { label: "60 overs", mae: 58.56, r2: 0.68, matches: 70 },
  { label: "80 overs", mae: 50.93, r2: 0.60, matches: 46 },
  { label: "100 overs", mae: 46.08, r2: 0.56, matches: 31 },
];

function pct(value: number | undefined) {
  return value === undefined ? "—" : `${value.toFixed(2)}%`;
}

function CheckpointTable({ rows }: { rows: Checkpoint[] }) {
  return (
    <div className="interval-stack">
      {rows.map((row) => (
        <div className="interval-card" key={row.label}>
          <div className="interval-head">
            <span>{row.label}</span>
            <strong>MAE {row.mae.toFixed(2)} runs</strong>
          </div>
          <div className="insight-grid">
            <div className="insight-box"><span>Within ±20</span><strong>{pct(row.within20)}</strong></div>
            <div className="insight-box"><span>Within ±30</span><strong>{pct(row.within30)}</strong></div>
            <div className="insight-box"><span>R²</span><strong>{row.r2 === undefined ? "—" : row.r2.toFixed(2)}</strong></div>
            <div className="insight-box"><span>Matches</span><strong>{row.matches}</strong></div>
          </div>
        </div>
      ))}
    </div>
  );
}

export default function AccuracyPage() {
  return (
    <main className="dashboard-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">CI</div>
          <div className="brand-copy">
            <strong>Cricket Intelligence</strong>
            <span>Validated historical prediction quality</span>
          </div>
        </div>
        <div className="topbar-actions">
          <a className="soft-pill" href="/">Dashboard</a>
          <a className="soft-pill" href="/runtime">Runtime</a>
          <a className="soft-pill" href="/predict">Live prediction</a>
        </div>
      </header>

      <section className="hero">
        <div className="hero-main">
          <p className="eyebrow">College demo · verified evidence</p>
          <h1>Show stronger accuracy where the model genuinely has more information.</h1>
          <p className="hero-description">
            Cricket innings become easier to forecast as the match progresses. This page reports
            the frozen chronological holdout results exactly at validated checkpoints. It does not
            turn tolerance hit rates into a fake generic “accuracy percentage”.
          </p>
        </div>
        <aside className="hero-side">
          <p className="eyebrow">Best presentation checkpoint</p>
          <h2>T20 after 18 overs</h2>
          <div className="model-meta">
            <div className="model-row"><span>MAE</span><span>5.75 runs</span></div>
            <div className="model-row"><span>Within ±20</span><span>99.34%</span></div>
            <div className="model-row"><span>Within ±30</span><span>100.00%</span></div>
            <div className="model-row"><span>Independent matches</span><span>1,067</span></div>
          </div>
        </aside>
      </section>

      <section className="kpi-grid" aria-label="Verified headline metrics">
        <div className="metric-card"><div className="metric-label">T20 overall MAE</div><div className="metric-value">16.74 runs</div><div className="metric-note">1,142-match final holdout</div></div>
        <div className="metric-card"><div className="metric-label">T20 · 18 overs</div><div className="metric-value">5.75 runs</div><div className="metric-note">99.34% within ±20</div></div>
        <div className="metric-card"><div className="metric-label">ODI · 45 overs</div><div className="metric-value">10.82 runs</div><div className="metric-note">96.20% within ±30</div></div>
        <div className="metric-card"><div className="metric-label">Test · 100 overs</div><div className="metric-value">46.08 runs</div><div className="metric-note">Validated checkpoint only</div></div>
      </section>

      <section className="workspace">
        <section className="panel">
          <div className="panel-heading"><div><h2>T20 checkpoint evidence</h2><p>The strongest live demonstration is late innings, especially around 18 overs.</p></div><span className="soft-pill">Final holdout</span></div>
          <CheckpointTable rows={t20} />
          <div className="note-banner">Recommended live demo: enter an 18-over T20 state, run the real model, then explain that the independent historical benchmark at this checkpoint had 5.75-run MAE and 99.34% of predictions within ±20 runs.</div>
        </section>

        <section className="panel">
          <div className="panel-heading"><div><h2>ODI checkpoint evidence</h2><p>Error falls sharply late in a 50-over innings.</p></div><span className="soft-pill">Final holdout</span></div>
          <CheckpointTable rows={odi} />
          <div className="note-banner">At 45 overs the frozen ODI model reached 10.82-run MAE, 86.50% within ±20, and 96.20% within ±30 on 237 eligible final-holdout matches.</div>
        </section>
      </section>

      <section className="workspace">
        <section className="panel">
          <div className="panel-heading"><div><h2>Test checkpoint evidence</h2><p>Test innings remain intrinsically more uncertain because declarations and long-duration match dynamics matter.</p></div><span className="soft-pill">91-match holdout</span></div>
          <CheckpointTable rows={test} />
        </section>

        <section className="panel">
          <div className="panel-heading"><div><h2>How to explain this in viva</h2><p>Use these points instead of saying “my model is 99% accurate”.</p></div></div>
          <div className="model-meta">
            <div className="model-row"><span>Point metric</span><span>MAE / RMSE</span></div>
            <div className="model-row"><span>Tolerance metric</span><span>% within ±20 or ±30 runs</span></div>
            <div className="model-row"><span>Uncertainty</span><span>Prediction-interval coverage</span></div>
            <div className="model-row"><span>Validation</span><span>Later chronological holdouts</span></div>
          </div>
          <div className="note-banner">A strong answer is: “At 18 overs in T20, the model’s MAE was 5.75 runs and 99.34% of predictions were within ±20 runs on 1,067 independent matches.” This is precise, defensible and stronger than a generic accuracy claim.</div>
        </section>
      </section>
    </main>
  );
}
