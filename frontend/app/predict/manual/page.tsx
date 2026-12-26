"use client";

import { FormEvent, useEffect, useMemo, useState } from "react";

type CricketFormat = "T20" | "ODI" | "TEST";

type RuntimeFormat = {
  format: CricketFormat;
  ready: boolean;
  reason: string;
  model_version?: string;
  context_before?: string;
  context_as_of?: string;
  prediction_policy: string;
};

type RuntimeReadiness = {
  status: "ready" | "degraded";
  all_formats_ready: boolean;
  formats: RuntimeFormat[];
};

type Interval = { lower: number; upper: number };

type Prediction = {
  format: CricketFormat;
  point_prediction: number;
  model_version: string;
  median?: number;
  interval_50?: Interval | null;
  interval_80?: Interval | null;
  interval_90?: Interval | null;
  uncertainty_status?: string;
  uncertainty_checkpoint?: string | null;
  checkpoint?: string;
  context_before?: string;
  context_as_of?: string;
};

type FormState = {
  runs: string;
  wickets: string;
  legalBalls: string;
  scheduledOvers: string;
  battingTeam: string;
  bowlingTeam: string;
  venue: string;
  matchDate: string;
  runsLast6: string;
  runsLast12: string;
  runsLast18: string;
  runsLast30: string;
  runsLast60: string;
  wicketsLast12: string;
  wicketsLast30: string;
  wicketsLast60: string;
  dotRateLast12: string;
  dotRateLast30: string;
  boundaryRateLast12: string;
  boundaryRateLast30: string;
  batterId: string;
  nonStrikerId: string;
  bowlerId: string;
  batterName: string;
  nonStrikerName: string;
  bowlerName: string;
};

const apiBase = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

const initialState: FormState = {
  runs: "",
  wickets: "",
  legalBalls: "",
  scheduledOvers: "",
  battingTeam: "",
  bowlingTeam: "",
  venue: "",
  matchDate: "",
  runsLast6: "",
  runsLast12: "",
  runsLast18: "",
  runsLast30: "",
  runsLast60: "",
  wicketsLast12: "",
  wicketsLast30: "",
  wicketsLast60: "",
  dotRateLast12: "",
  dotRateLast30: "",
  boundaryRateLast12: "",
  boundaryRateLast30: "",
  batterId: "",
  nonStrikerId: "",
  bowlerId: "",
  batterName: "",
  nonStrikerName: "",
  bowlerName: "",
};

// Synthetic inputs from scripts/college_demo_smoke.py. Outputs always come from the API.
const examples: Record<CricketFormat, Partial<FormState>> = {
  T20: {
    runs: "158", wickets: "5", legalBalls: "108", scheduledOvers: "20",
    runsLast6: "10", runsLast12: "20", runsLast18: "31", wicketsLast12: "1",
    dotRateLast12: "0.33", boundaryRateLast12: "0.17",
    batterId: "college-demo-batter", nonStrikerId: "college-demo-nonstriker",
    bowlerId: "college-demo-bowler",
  },
  ODI: {
    runs: "252", wickets: "6", legalBalls: "270", scheduledOvers: "50",
    runsLast12: "14", runsLast30: "34", runsLast60: "68", wicketsLast30: "1",
    dotRateLast30: "0.33", boundaryRateLast30: "0.13",
    batterName: "Demo Batter", nonStrikerName: "Demo Non-Striker", bowlerName: "Demo Bowler",
  },
  TEST: {
    runs: "330", wickets: "7", legalBalls: "600",
    runsLast12: "8", runsLast30: "20", runsLast60: "40",
    wicketsLast30: "1", wicketsLast60: "2", dotRateLast30: "0.50", boundaryRateLast30: "0.10",
  },
};

const testCheckpoints = [
  { label: "20 overs", balls: "120" },
  { label: "40 overs", balls: "240" },
  { label: "60 overs", balls: "360" },
  { label: "80 overs", balls: "480" },
  { label: "100 overs", balls: "600" },
];

function numeric(value: string, label: string): number {
  if (value.trim() === "") {
    throw new Error(`${label} is required`);
  }
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) {
    throw new Error(`${label} must be a number`);
  }
  return parsed;
}

function requiredText(value: string, label: string): string {
  const trimmed = value.trim();
  if (!trimmed) {
    throw new Error(`${label} is required`);
  }
  return trimmed;
}

function optionalText(value: string): string | undefined {
  const trimmed = value.trim();
  return trimmed || undefined;
}

function formatApiError(payload: unknown): string {
  if (typeof payload === "string") return payload;
  if (payload && typeof payload === "object" && "detail" in payload) {
    const detail = (payload as { detail: unknown }).detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      return detail
        .map((item) => {
          if (item && typeof item === "object" && "msg" in item) {
            return String((item as { msg: unknown }).msg);
          }
          return String(item);
        })
        .join("; ");
    }
  }
  return "Prediction request failed";
}

function intervalLabel(interval: Interval | null | undefined) {
  if (!interval) return "Not calibrated at this state";
  return `${interval.lower.toFixed(1)} – ${interval.upper.toFixed(1)} runs`;
}

export default function PredictPage() {
  const [format, setFormat] = useState<CricketFormat>("T20");
  const [form, setForm] = useState<FormState>(initialState);
  const [offline, setOffline] = useState(false);
  const [readiness, setReadiness] = useState<RuntimeReadiness | null>(null);
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    let active = true;
    async function loadReadiness() {
      try {
        const response = await fetch(`${apiBase}/v1/runtime/readiness`, { cache: "no-store" });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const payload = (await response.json()) as RuntimeReadiness;
        if (active) setReadiness(payload);
      } catch {
        if (active) setOffline(true);
      }
    }
    void loadReadiness();
    return () => {
      active = false;
    };
  }, []);

  const selectedRuntime = useMemo(
    () => readiness?.formats.find((item) => item.format === format),
    [format, readiness],
  );

  useEffect(() => {
    setPrediction(null);
    setError(null);
    setForm((current) => ({
      ...initialState,
      battingTeam: current.battingTeam,
      bowlingTeam: current.bowlingTeam,
      venue: current.venue,
      matchDate:
        format === "T20"
          ? current.matchDate
          : selectedRuntime?.context_before ?? current.matchDate,
      scheduledOvers: format === "T20" ? "20" : format === "ODI" ? "50" : "",
      legalBalls: format === "TEST" ? "120" : "",
    }));
  }, [format, selectedRuntime?.context_before]);

  function update<K extends keyof FormState>(key: K, value: FormState[K]) {
    setForm((current) => ({ ...current, [key]: value }));
  }

  function buildState(): Record<string, unknown> {
    const common = {
      runs: numeric(form.runs, "Runs"),
      wickets: numeric(form.wickets, "Wickets"),
      legal_balls: numeric(form.legalBalls, "Legal balls"),
      balls_per_over: 6,
      batting_team: requiredText(form.battingTeam, "Batting team"),
      bowling_team: requiredText(form.bowlingTeam, "Bowling team"),
      venue: optionalText(form.venue),
    };

    if (format === "T20") {
      return {
        ...common,
        scheduled_overs: numeric(form.scheduledOvers, "Scheduled overs"),
        runs_last_6: numeric(form.runsLast6, "Runs in last 6 legal balls"),
        runs_last_12: numeric(form.runsLast12, "Runs in last 12 legal balls"),
        runs_last_18: numeric(form.runsLast18, "Runs in last 18 legal balls"),
        wickets_last_12: numeric(form.wicketsLast12, "Wickets in last 12 legal balls"),
        dot_rate_last_12: numeric(form.dotRateLast12, "Dot rate in last 12"),
        boundary_rate_last_12: numeric(form.boundaryRateLast12, "Boundary rate in last 12"),
        match_date: optionalText(form.matchDate),
        batter_id: optionalText(form.batterId),
        non_striker_id: optionalText(form.nonStrikerId),
        bowler_id: optionalText(form.bowlerId),
      };
    }

    if (format === "ODI") {
      return {
        ...common,
        scheduled_overs: numeric(form.scheduledOvers, "Scheduled overs"),
        runs_last_12: numeric(form.runsLast12, "Runs in last 12 legal balls"),
        runs_last_30: numeric(form.runsLast30, "Runs in last 30 legal balls"),
        runs_last_60: numeric(form.runsLast60, "Runs in last 60 legal balls"),
        wickets_last_30: numeric(form.wicketsLast30, "Wickets in last 30 legal balls"),
        dot_rate_last_30: numeric(form.dotRateLast30, "Dot rate in last 30"),
        boundary_rate_last_30: numeric(form.boundaryRateLast30, "Boundary rate in last 30"),
        match_date: requiredText(form.matchDate, "Match date"),
        batter_id: optionalText(form.batterId),
        batter_name: optionalText(form.batterName),
        non_striker_id: optionalText(form.nonStrikerId),
        non_striker_name: optionalText(form.nonStrikerName),
        bowler_id: optionalText(form.bowlerId),
        bowler_name: optionalText(form.bowlerName),
      };
    }

    return {
      ...common,
      runs_last_12: numeric(form.runsLast12, "Runs in last 12 legal balls"),
      runs_last_30: numeric(form.runsLast30, "Runs in last 30 legal balls"),
      runs_last_60: numeric(form.runsLast60, "Runs in last 60 legal balls"),
      wickets_last_30: numeric(form.wicketsLast30, "Wickets in last 30 legal balls"),
      wickets_last_60: numeric(form.wicketsLast60, "Wickets in last 60 legal balls"),
      dot_rate_last_30: numeric(form.dotRateLast30, "Dot rate in last 30"),
      boundary_rate_last_30: numeric(form.boundaryRateLast30, "Boundary rate in last 30"),
      match_date: requiredText(form.matchDate, "Match date"),
    };
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError(null);
    setPrediction(null);

    if (selectedRuntime && !selectedRuntime.ready) {
      setError(`The ${format} runtime is not ready: ${selectedRuntime.reason.replaceAll("_", " ")}.`);
      return;
    }

    try {
      const state = buildState();
      setSubmitting(true);
      const response = await fetch(`${apiBase}/v1/predict/innings-total`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ format, state }),
      });
      const payload = (await response.json()) as unknown;
      if (!response.ok) throw new Error(formatApiError(payload));
      setPrediction(payload as Prediction);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Prediction request failed");
    } finally {
      setSubmitting(false);
    }
  }

  const contextDate = selectedRuntime?.context_before ?? selectedRuntime?.context_as_of;
  const canSubmit = !submitting && selectedRuntime?.ready === true;

  function loadExample() {
    setPrediction(null);
    setError(null);
    const team = format === "T20" ? "College Demo" : format === "ODI" ? "College Demo ODI" : "College Demo Test";
    setForm({
      ...initialState,
      battingTeam: team + " XI",
      bowlingTeam: team + " Bowling XI",
      venue: "College Demo Ground",
      matchDate: contextDate ?? "",
      ...examples[format],
    });
  }

  return (
    <main className="dashboard-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">CI</div>
          <div className="brand-copy">
            <strong>Cricket Intelligence</strong>
            <span>Unified innings-total prediction</span>
          </div>
        </div>
        <div className="topbar-actions">
          <a className="soft-pill" href="/runtime">Runtime</a>
          <span className={`status-pill ${selectedRuntime?.ready ? "online" : ""}`}>
            <span className="status-dot" />
            {selectedRuntime ? (selectedRuntime.ready ? `${format} ready` : `${format} unavailable`) : offline ? "API offline" : "Checking runtime"}
          </span>
        </div>
      </header>

      <section className="hero">
        <div className="hero-main">
          <p className="eyebrow">Format-aware serving</p>
          <h1>Predict the innings total</h1>
          <p className="hero-description">
            Choose a format, load a sample innings or enter your own match details, then select
            “Predict innings total” below. Each sample uses fictional teams and the loaded model’s date.
          </p>
          <div className="format-row">
            {(["T20", "ODI", "TEST"] as const).map((option) => (
              <button
                className={`format-pill ${format === option ? "active" : ""}`}
                key={option}
                type="button"
                disabled={submitting}
                onClick={() => setFormat(option)}
              >
                {option === "TEST" ? "Test" : option}
              </button>
            ))}
            <button className="format-pill" type="button" disabled={!canSubmit} onClick={loadExample}>
              Load sample innings
            </button>
          </div>
        </div>

        <aside className="hero-side">
          <div>
            <p className="eyebrow">Selected contract</p>
            <h2>{format === "TEST" ? "Test" : format} runtime</h2>
          </div>
          <div className="model-meta">
            <div className="model-row">
              <span>Runtime</span>
              <span>{selectedRuntime?.ready ? "Ready" : selectedRuntime ? "Unavailable" : "Checking"}</span>
            </div>
            <div className="model-row">
              <span>Model version</span>
              <span>{selectedRuntime?.model_version ?? "—"}</span>
            </div>
            <div className="model-row">
              <span>Context date</span>
              <span>{contextDate ?? "—"}</span>
            </div>
            <div className="model-row">
              <span>Policy</span>
              <span>{selectedRuntime?.prediction_policy ?? "Format-specific validation"}</span>
            </div>
          </div>
        </aside>
      </section>

      {offline || selectedRuntime?.ready === false ? (
        <div className="note-banner" role="alert">
          {offline ? "Cannot reach the prediction API." : selectedRuntime?.reason.replaceAll("_", " ")}
          {" "}For a local demo, run <code>python -m scripts.local_demo</code> from the project root
          and refresh this page once the models are ready. <a href="/runtime">Check runtime</a>
        </div>
      ) : null}
      <section className="workspace">
        <form className="panel" onSubmit={submit}>
          <div className="panel-heading">
            <div>
              <h2>{format === "TEST" ? "Test" : format} live state</h2>
              <p>Only observed state belongs here. Do not enter a future result or terminal score.</p>
            </div>
            <span className="soft-pill">6-ball overs</span>
          </div>

          <div className="form-section">
            <div className="section-label">Match</div>
            <div className="field-grid">
              <div className="field">
                <label htmlFor="batting-team">Batting team</label>
                <input id="batting-team" value={form.battingTeam} onChange={(event) => update("battingTeam", event.target.value)} required />
              </div>
              <div className="field">
                <label htmlFor="bowling-team">Bowling team</label>
                <input id="bowling-team" value={form.bowlingTeam} onChange={(event) => update("bowlingTeam", event.target.value)} required />
              </div>
              <div className="field">
                <label htmlFor="venue">Venue</label>
                <input id="venue" value={form.venue} onChange={(event) => update("venue", event.target.value)} />
              </div>
              <div className="field">
                <label htmlFor="match-date">Match date {format === "T20" ? "(if required by bundle)" : ""}</label>
                <input id="match-date" type="date" value={form.matchDate} onChange={(event) => update("matchDate", event.target.value)} required={format !== "T20"} />
                {contextDate ? <span className="helper">Configured context is scoped to {contextDate}.</span> : null}
              </div>
            </div>
          </div>

          <div className="form-section">
            <div className="section-label">Score state</div>
            <div className="field-grid">
              <div className="field">
                <label htmlFor="runs">Runs</label>
                <input id="runs" inputMode="numeric" type="number" min="0" value={form.runs} onChange={(event) => update("runs", event.target.value)} required />
              </div>
              <div className="field">
                <label htmlFor="wickets">Wickets</label>
                <input id="wickets" inputMode="numeric" type="number" min="0" max={format === "TEST" ? 9 : 10} value={form.wickets} onChange={(event) => update("wickets", event.target.value)} required />
              </div>
              <div className="field">
                <label htmlFor="legal-balls">{format === "TEST" ? "Validated checkpoint" : "Legal balls elapsed"}</label>
                {format === "TEST" ? (
                  <select id="legal-balls" value={form.legalBalls} onChange={(event) => update("legalBalls", event.target.value)}>
                    {testCheckpoints.map((checkpoint) => (
                      <option value={checkpoint.balls} key={checkpoint.balls}>{checkpoint.label} · {checkpoint.balls} balls</option>
                    ))}
                  </select>
                ) : (
                  <input id="legal-balls" inputMode="numeric" type="number" min="1" value={form.legalBalls} onChange={(event) => update("legalBalls", event.target.value)} required />
                )}
              </div>
              {format !== "TEST" ? (
                <div className="field">
                  <label htmlFor="scheduled-overs">Scheduled overs</label>
                  <input id="scheduled-overs" inputMode="numeric" type="number" min="1" max={format === "T20" ? 20 : 50} value={form.scheduledOvers} onChange={(event) => update("scheduledOvers", event.target.value)} required />
                  <span className="helper">Use the actual scheduled innings length for reduced matches.</span>
                </div>
              ) : null}
            </div>
          </div>

          <div className="form-section">
            <div className="section-label">Recent legal-ball state</div>
            {format === "T20" ? (
              <div className="field-grid">
                <div className="field"><label>Runs last 6</label><input type="number" min="0" value={form.runsLast6} onChange={(event) => update("runsLast6", event.target.value)} required /></div>
                <div className="field"><label>Runs last 12</label><input type="number" min="0" value={form.runsLast12} onChange={(event) => update("runsLast12", event.target.value)} required /></div>
                <div className="field"><label>Runs last 18</label><input type="number" min="0" value={form.runsLast18} onChange={(event) => update("runsLast18", event.target.value)} required /></div>
                <div className="field"><label>Wickets last 12</label><input type="number" min="0" max="10" value={form.wicketsLast12} onChange={(event) => update("wicketsLast12", event.target.value)} required /></div>
                <div className="field"><label>Dot rate last 12</label><input type="number" min="0" max="1" step="0.01" value={form.dotRateLast12} onChange={(event) => update("dotRateLast12", event.target.value)} required /><span className="helper">Enter 0–1, not a percentage.</span></div>
                <div className="field"><label>Boundary rate last 12</label><input type="number" min="0" max="1" step="0.01" value={form.boundaryRateLast12} onChange={(event) => update("boundaryRateLast12", event.target.value)} required /><span className="helper">Enter 0–1, not a percentage.</span></div>
              </div>
            ) : (
              <div className="field-grid">
                <div className="field"><label>Runs last 12</label><input type="number" min="0" value={form.runsLast12} onChange={(event) => update("runsLast12", event.target.value)} required /></div>
                <div className="field"><label>Runs last 30</label><input type="number" min="0" value={form.runsLast30} onChange={(event) => update("runsLast30", event.target.value)} required /></div>
                <div className="field"><label>Runs last 60</label><input type="number" min="0" value={form.runsLast60} onChange={(event) => update("runsLast60", event.target.value)} required /></div>
                <div className="field"><label>Wickets last 30</label><input type="number" min="0" max="10" value={form.wicketsLast30} onChange={(event) => update("wicketsLast30", event.target.value)} required /></div>
                {format === "TEST" ? <div className="field"><label>Wickets last 60</label><input type="number" min="0" max="9" value={form.wicketsLast60} onChange={(event) => update("wicketsLast60", event.target.value)} required /></div> : null}
                <div className="field"><label>Dot rate last 30</label><input type="number" min="0" max="1" step="0.01" value={form.dotRateLast30} onChange={(event) => update("dotRateLast30", event.target.value)} required /><span className="helper">Enter 0–1, not a percentage.</span></div>
                <div className="field"><label>Boundary rate last 30</label><input type="number" min="0" max="1" step="0.01" value={form.boundaryRateLast30} onChange={(event) => update("boundaryRateLast30", event.target.value)} required /><span className="helper">Enter 0–1, not a percentage.</span></div>
              </div>
            )}
          </div>

          {format === "ODI" ? (
            <div className="form-section">
              <div className="section-label">Current players</div>
              <p className="helper">For every role, provide a player ID or player name. Names are not fabricated by the UI.</p>
              <div className="field-grid">
                <div className="field"><label>Batter name</label><input value={form.batterName} onChange={(event) => update("batterName", event.target.value)} /></div>
                <div className="field"><label>Batter ID</label><input value={form.batterId} onChange={(event) => update("batterId", event.target.value)} /></div>
                <div className="field"><label>Non-striker name</label><input value={form.nonStrikerName} onChange={(event) => update("nonStrikerName", event.target.value)} /></div>
                <div className="field"><label>Non-striker ID</label><input value={form.nonStrikerId} onChange={(event) => update("nonStrikerId", event.target.value)} /></div>
                <div className="field"><label>Bowler name</label><input value={form.bowlerName} onChange={(event) => update("bowlerName", event.target.value)} /></div>
                <div className="field"><label>Bowler ID</label><input value={form.bowlerId} onChange={(event) => update("bowlerId", event.target.value)} /></div>
              </div>
            </div>
          ) : null}

          {format === "T20" ? (
            <div className="form-section">
              <div className="section-label">Player context IDs</div>
              <div className="field-grid">
                <div className="field"><label>Batter ID</label><input value={form.batterId} onChange={(event) => update("batterId", event.target.value)} /></div>
                <div className="field"><label>Non-striker ID</label><input value={form.nonStrikerId} onChange={(event) => update("nonStrikerId", event.target.value)} /></div>
                <div className="field"><label>Bowler ID</label><input value={form.bowlerId} onChange={(event) => update("bowlerId", event.target.value)} /></div>
              </div>
              <span className="helper">A deployed player-aware T20 bundle may require these identifiers.</span>
            </div>
          ) : null}

          <button className="primary-button" type="submit" disabled={!canSubmit}>
            {submitting ? "Predicting…" : selectedRuntime?.ready === false ? `${format} runtime unavailable` : "Predict innings total"}
          </button>
          {error ? <div className="error-banner">{error}</div> : null}
          {format === "TEST" ? <div className="note-banner">Test serving is intentionally checkpoint-only. The UI does not offer intermediate overs because that would exceed the validated research contract.</div> : null}
        </form>

        <section className="result-card">
          <div className="result-heading">
            <div>
              <h2>Prediction</h2>
              <p>Point forecast and only the uncertainty information validated for this format/state.</p>
            </div>
            {prediction ? <span className="soft-pill">{prediction.model_version}</span> : null}
          </div>

          {!prediction ? (
            <div className="result-empty">
              <div>
                <div className="empty-visual">◌</div>
                <h3>No prediction yet</h3>
                <p>Complete the observed match state. The backend will enforce the selected format’s frozen feature and serving contract.</p>
              </div>
            </div>
          ) : (
            <>
              <div className="score-hero">
                <div>
                  <div className="score-label">Predicted terminal first-innings total</div>
                  <div className="score-value">{prediction.point_prediction.toFixed(1)}<small>runs</small></div>
                </div>
                <div className="confidence-orb">
                  <div><strong>{prediction.format === "TEST" ? "CP" : prediction.format}</strong><span>{prediction.checkpoint ?? prediction.uncertainty_checkpoint ?? "live state"}</span></div>
                </div>
              </div>

              <div className="interval-stack">
                <div className="interval-card">
                  <div className="interval-head"><span>50% interval</span><strong>{intervalLabel(prediction.interval_50)}</strong></div>
                </div>
                <div className="interval-card">
                  <div className="interval-head"><span>80% interval</span><strong>{intervalLabel(prediction.interval_80)}</strong></div>
                </div>
                <div className="interval-card">
                  <div className="interval-head"><span>90% interval</span><strong>{intervalLabel(prediction.interval_90)}</strong></div>
                </div>
              </div>

              <div className="insight-grid">
                <div className="insight-box"><span>Format</span><strong>{prediction.format === "TEST" ? "Test" : prediction.format}</strong></div>
                <div className="insight-box"><span>Context</span><strong>{prediction.context_before ?? prediction.context_as_of ?? "Bundled"}</strong></div>
                <div className="insight-box"><span>Uncertainty</span><strong>{prediction.uncertainty_status?.replaceAll("_", " ") ?? (prediction.checkpoint ? "checkpoint calibrated" : "calibrated")}</strong></div>
              </div>

              {prediction.format === "ODI" && !prediction.interval_90 ? (
                <div className="note-banner">This ODI state is between calibrated checkpoints. The validated point forecast is shown, but the service intentionally does not invent an interval for this state.</div>
              ) : null}
              <div className="note-banner">This is a score-forecasting analytics output. It is not a generic “accuracy” percentage and does not change the frozen historical evaluation evidence.</div>
            </>
          )}
        </section>
      </section>
    </main>
  );
}
