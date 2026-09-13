"use client";

import { FormEvent, useEffect, useMemo, useState } from "react";

type Interval = { lower: number; upper: number };

type Prediction = {
  format: "T20";
  point_prediction: number;
  median: number;
  interval_50: Interval;
  interval_80: Interval;
  interval_90: Interval;
  model_version: string;
  context_as_of: string;
};

type ModelInfo = {
  format: string;
  model_version: string;
  context_as_of: string;
};

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

function round(value: number, digits = 1) {
  const factor = 10 ** digits;
  return Math.round(value * factor) / factor;
}

function intervalWidth(interval: Interval) {
  return Math.max(interval.upper - interval.lower, 1);
}

export default function DashboardPage() {
  const [battingTeam, setBattingTeam] = useState("India");
  const [bowlingTeam, setBowlingTeam] = useState("Australia");
  const [venue, setVenue] = useState("Wankhede Stadium");
  const [runs, setRuns] = useState(92);
  const [wickets, setWickets] = useState(3);
  const [completedOvers, setCompletedOvers] = useState(10);
  const [ballsInOver, setBallsInOver] = useState(2);
  const [scheduledOvers, setScheduledOvers] = useState(20);
  const [runsLast6, setRunsLast6] = useState(11);
  const [runsLast12, setRunsLast12] = useState(22);
  const [runsLast18, setRunsLast18] = useState(31);
  const [wicketsLast12, setWicketsLast12] = useState(1);
  const [dotRate, setDotRate] = useState(33);
  const [boundaryRate, setBoundaryRate] = useState(25);
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [modelOnline, setModelOnline] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const legalBalls = completedOvers * 6 + ballsInOver;
  const totalBalls = scheduledOvers * 6;
  const ballsRemaining = Math.max(totalBalls - legalBalls, 0);
  const currentRunRate = legalBalls > 0 ? (runs * 6) / legalBalls : 0;
  const projectedAtCurrentRate = legalBalls > 0 ? (runs / legalBalls) * totalBalls : 0;
  const progress = totalBalls > 0 ? Math.min((legalBalls / totalBalls) * 100, 100) : 0;

  const matchPhase = useMemo(() => {
    if (progress <= 30) return "Powerplay";
    if (progress <= 75) return "Middle overs";
    return "Death overs";
  }, [progress]);

  useEffect(() => {
    let active = true;

    async function loadModel() {
      try {
        const response = await fetch(`${API_URL}/v1/models/current`, { cache: "no-store" });
        if (!response.ok) throw new Error("model unavailable");
        const data = (await response.json()) as ModelInfo;
        if (active) {
          setModelInfo(data);
          setModelOnline(true);
        }
      } catch {
        if (active) {
          setModelInfo(null);
          setModelOnline(false);
        }
      }
    }

    loadModel();
    return () => {
      active = false;
    };
  }, []);

  function loadExample() {
    setBattingTeam("India");
    setBowlingTeam("Australia");
    setVenue("Wankhede Stadium");
    setRuns(92);
    setWickets(3);
    setCompletedOvers(10);
    setBallsInOver(2);
    setScheduledOvers(20);
    setRunsLast6(11);
    setRunsLast12(22);
    setRunsLast18(31);
    setWicketsLast12(1);
    setDotRate(33);
    setBoundaryRate(25);
    setPrediction(null);
    setError(null);
  }

  async function predict(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setLoading(true);
    setError(null);

    try {
      if (ballsInOver < 0 || ballsInOver > 5) {
        throw new Error("Balls in current over must be between 0 and 5.");
      }
      if (runsLast6 > runsLast12 || runsLast12 > runsLast18) {
        throw new Error("Recent runs must satisfy last 6 ≤ last 12 ≤ last 18.");
      }

      const response = await fetch(`${API_URL}/v1/predict/t20/innings-total`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          format: "T20",
          runs,
          wickets,
          legal_balls: legalBalls,
          scheduled_overs: scheduledOvers,
          balls_per_over: 6,
          batting_team: battingTeam.trim(),
          bowling_team: bowlingTeam.trim(),
          venue: venue.trim() || null,
          runs_last_6: runsLast6,
          runs_last_12: runsLast12,
          runs_last_18: runsLast18,
          wickets_last_12: wicketsLast12,
          dot_rate_last_12: dotRate / 100,
          boundary_rate_last_12: boundaryRate / 100,
        }),
      });

      if (!response.ok) {
        const body = (await response.json().catch(() => null)) as { detail?: string } | null;
        throw new Error(body?.detail ?? `Prediction failed with status ${response.status}.`);
      }

      const data = (await response.json()) as Prediction;
      setPrediction(data);
      setModelOnline(true);
    } catch (caught) {
      setPrediction(null);
      setError(caught instanceof Error ? caught.message : "Prediction failed.");
    } finally {
      setLoading(false);
    }
  }

  const intervalScale = prediction ? Math.max(intervalWidth(prediction.interval_90), 1) : 1;

  return (
    <main className="dashboard-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">CI</div>
          <div className="brand-copy">
            <strong>Cricket Intelligence</strong>
            <span>Advanced score forecasting platform</span>
          </div>
        </div>
        <div className="topbar-actions">
          <span className="soft-pill">T20 Engine</span>
          <span className={`status-pill ${modelOnline ? "online" : ""}`}>
            <span className="status-dot" />
            {modelOnline ? "Model online" : "Model offline"}
          </span>
        </div>
      </header>

      <section className="hero">
        <div className="hero-main">
          <p className="eyebrow">AI cricket analytics</p>
          <h1>Predict the innings, not just the score.</h1>
          <p className="hero-description">
            A leakage-safe T20 forecasting dashboard with live match context, momentum signals,
            historical priors and calibrated prediction ranges instead of a single overconfident number.
          </p>
          <div className="format-row">
            <span className="format-pill active">T20 · Live</span>
            <span className="format-pill disabled">ODI · Next phase</span>
            <span className="format-pill disabled">Test · Planned</span>
          </div>
        </div>

        <aside className="hero-side">
          <div>
            <p className="eyebrow">Production status</p>
            <h2>Current model</h2>
          </div>
          <div className="model-meta">
            <div className="model-row">
              <span>Status</span>
              <span>{modelOnline ? "Ready" : "Awaiting trained artifact"}</span>
            </div>
            <div className="model-row">
              <span>Version</span>
              <span>{modelInfo?.model_version ?? "Not loaded"}</span>
            </div>
            <div className="model-row">
              <span>Context through</span>
              <span>{modelInfo?.context_as_of ?? "—"}</span>
            </div>
            <div className="model-row">
              <span>Forecast type</span>
              <span>Point + quantiles</span>
            </div>
          </div>
        </aside>
      </section>

      <section className="kpi-grid" aria-label="Live match summary">
        <div className="metric-card">
          <div className="metric-label">Current score</div>
          <div className="metric-value">{runs}/{wickets}</div>
          <div className="metric-note">after {completedOvers}.{ballsInOver} overs</div>
        </div>
        <div className="metric-card">
          <div className="metric-label">Current run rate</div>
          <div className="metric-value">{round(currentRunRate, 2)}</div>
          <div className="metric-note">runs per over</div>
        </div>
        <div className="metric-card">
          <div className="metric-label">Match phase</div>
          <div className="metric-value">{matchPhase}</div>
          <div className="metric-note">{round(progress, 0)}% innings complete</div>
        </div>
        <div className="metric-card">
          <div className="metric-label">Simple projection</div>
          <div className="metric-value">{legalBalls ? round(projectedAtCurrentRate, 0) : "—"}</div>
          <div className="metric-note">current RR baseline only</div>
        </div>
      </section>

      <section className="workspace">
        <form className="panel" onSubmit={predict}>
          <div className="panel-heading">
            <div>
              <h2>Live match inputs</h2>
              <p>Enter what is known at the current ball. No future-match information is used.</p>
            </div>
            <button className="ghost-button" type="button" onClick={loadExample}>Example</button>
          </div>

          <div className="form-section">
            <div className="section-label"><span>Match context</span><span>01</span></div>
            <div className="field-grid">
              <div className="field">
                <label htmlFor="batting-team">Batting team</label>
                <input id="batting-team" value={battingTeam} onChange={(e) => setBattingTeam(e.target.value)} required />
              </div>
              <div className="field">
                <label htmlFor="bowling-team">Bowling team</label>
                <input id="bowling-team" value={bowlingTeam} onChange={(e) => setBowlingTeam(e.target.value)} required />
              </div>
              <div className="field">
                <label htmlFor="venue">Venue</label>
                <input id="venue" value={venue} onChange={(e) => setVenue(e.target.value)} placeholder="Optional" />
              </div>
              <div className="field">
                <label htmlFor="scheduled-overs">Scheduled overs</label>
                <input id="scheduled-overs" type="number" min="1" max="20" value={scheduledOvers} onChange={(e) => setScheduledOvers(Number(e.target.value))} />
              </div>
            </div>
          </div>

          <div className="form-section">
            <div className="section-label"><span>Score state</span><span>02</span></div>
            <div className="field-grid">
              <div className="field">
                <label htmlFor="runs">Runs</label>
                <input id="runs" type="number" min="0" value={runs} onChange={(e) => setRuns(Number(e.target.value))} />
              </div>
              <div className="field">
                <label htmlFor="wickets">Wickets</label>
                <input id="wickets" type="number" min="0" max="9" value={wickets} onChange={(e) => setWickets(Number(e.target.value))} />
              </div>
              <div className="field">
                <label htmlFor="overs">Completed overs</label>
                <input id="overs" type="number" min="0" max="19" value={completedOvers} onChange={(e) => setCompletedOvers(Number(e.target.value))} />
              </div>
              <div className="field">
                <label htmlFor="balls">Balls in current over</label>
                <input id="balls" type="number" min="0" max="5" value={ballsInOver} onChange={(e) => setBallsInOver(Number(e.target.value))} />
                <span className="helper">Use 10 overs + 2 balls for 10.2 overs.</span>
              </div>
            </div>
          </div>

          <div className="form-section">
            <div className="section-label"><span>Recent momentum</span><span>03</span></div>
            <div className="field-grid">
              <div className="field">
                <label htmlFor="last6">Runs · last 6 balls</label>
                <input id="last6" type="number" min="0" value={runsLast6} onChange={(e) => setRunsLast6(Number(e.target.value))} />
              </div>
              <div className="field">
                <label htmlFor="last12">Runs · last 12 balls</label>
                <input id="last12" type="number" min="0" value={runsLast12} onChange={(e) => setRunsLast12(Number(e.target.value))} />
              </div>
              <div className="field">
                <label htmlFor="last18">Runs · last 18 balls</label>
                <input id="last18" type="number" min="0" value={runsLast18} onChange={(e) => setRunsLast18(Number(e.target.value))} />
              </div>
              <div className="field">
                <label htmlFor="recent-wickets">Wickets · last 12 balls</label>
                <input id="recent-wickets" type="number" min="0" max="10" value={wicketsLast12} onChange={(e) => setWicketsLast12(Number(e.target.value))} />
              </div>
              <div className="field">
                <label htmlFor="dot-rate">Dot-ball rate · last 12 (%)</label>
                <input id="dot-rate" type="number" min="0" max="100" value={dotRate} onChange={(e) => setDotRate(Number(e.target.value))} />
              </div>
              <div className="field">
                <label htmlFor="boundary-rate">Boundary rate · last 12 (%)</label>
                <input id="boundary-rate" type="number" min="0" max="100" value={boundaryRate} onChange={(e) => setBoundaryRate(Number(e.target.value))} />
              </div>
            </div>
          </div>

          <button className="primary-button" type="submit" disabled={loading}>
            {loading ? "Running forecast…" : "Generate T20 forecast"}
          </button>

          {error && <div className="error-banner">{error}</div>}
          {!modelOnline && (
            <div className="note-banner">
              Dashboard is ready, but a trained model artifact must be configured in the backend before live predictions can run.
            </div>
          )}
        </form>

        <section className="result-card" aria-live="polite">
          <div className="result-heading">
            <div>
              <h2>Forecast intelligence</h2>
              <p>Point forecast plus uncertainty bands for the final first-innings total.</p>
            </div>
            <span className="soft-pill">{ballsRemaining} balls left</span>
          </div>

          {!prediction ? (
            <div className="result-empty">
              <div>
                <div className="empty-visual">◒</div>
                <h3>Your forecast will appear here</h3>
                <p>
                  Enter the live score and momentum state. The model will return a central estimate and calibrated ranges so uncertainty stays visible.
                </p>
              </div>
            </div>
          ) : (
            <>
              <div className="score-hero">
                <div>
                  <div className="score-label">Predicted final total</div>
                  <div className="score-value">
                    {round(prediction.point_prediction, 0)}
                    <small>runs</small>
                  </div>
                  <div className="metric-note">Median forecast: {round(prediction.median, 0)} runs</div>
                </div>
                <div className="confidence-orb">
                  <div><strong>90%</strong><span>range shown</span></div>
                </div>
              </div>

              <div className="interval-stack">
                {([
                  ["50% central range", prediction.interval_50],
                  ["80% central range", prediction.interval_80],
                  ["90% central range", prediction.interval_90],
                ] as const).map(([label, interval]) => (
                  <div className="interval-card" key={label}>
                    <div className="interval-head">
                      <span>{label}</span>
                      <strong>{round(interval.lower, 0)} – {round(interval.upper, 0)}</strong>
                    </div>
                    <div className="interval-track">
                      <div
                        className="interval-fill"
                        style={{ width: `${Math.max(18, (intervalWidth(interval) / intervalScale) * 100)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>

              <div className="insight-grid">
                <div className="insight-box">
                  <span>Current RR</span>
                  <strong>{round(currentRunRate, 2)}</strong>
                </div>
                <div className="insight-box">
                  <span>Runs needed vs RR projection</span>
                  <strong>{round(prediction.point_prediction - projectedAtCurrentRate, 0)}</strong>
                </div>
                <div className="insight-box">
                  <span>90% uncertainty width</span>
                  <strong>{round(intervalWidth(prediction.interval_90), 0)} runs</strong>
                </div>
              </div>

              <div className="note-banner">
                Model {prediction.model_version} · historical context through {prediction.context_as_of}. A prediction interval is not a guarantee; it represents model uncertainty measured from historical validation.
              </div>
            </>
          )}
        </section>
      </section>
    </main>
  );
}
