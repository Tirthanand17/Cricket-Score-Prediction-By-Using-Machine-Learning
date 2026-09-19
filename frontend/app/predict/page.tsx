"use client";

import { useEffect, useMemo, useState } from "react";

type LiveMatch = {
  fixture_id: string;
  format: "T20" | "ODI" | "TEST";
  local_team: string;
  visitor_team: string;
  status: string;
  starting_at?: string | null;
  venue?: string | null;
};

type Interval = { lower: number; upper: number };

type Prediction = {
  point_prediction: number;
  median?: number;
  interval_50?: Interval | null;
  interval_80?: Interval | null;
  interval_90?: Interval | null;
  model_version?: string;
  context_as_of?: string;
  context_before?: string;
};

type MatchPrediction = {
  provider: string;
  fixture_id: string;
  format: "T20" | "ODI" | "TEST";
  innings_no: number;
  status?: string | null;
  match_date: string;
  batting_team: string;
  bowling_team: string;
  venue?: string | null;
  target_runs?: number | null;
  runs_required?: number | null;
  revised_target?: boolean;
  score: {
    runs: number;
    wickets: number;
    legal_balls: number;
    overs: string;
    balls_per_over: number;
  };
  players: {
    batter?: string | null;
    non_striker?: string | null;
    bowler?: string | null;
    identity_status: string;
  };
  prediction_status: string;
  prediction?: Prediction | null;
  detail?: string;
  next_checkpoint_overs?: number | null;
};

const apiBase = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

function intervalText(interval?: Interval | null) {
  if (!interval) return "—";
  return `${interval.lower.toFixed(0)} – ${interval.upper.toFixed(0)}`;
}

function modelContext(prediction?: Prediction | null) {
  return prediction?.context_before ?? prediction?.context_as_of ?? "—";
}

export default function PredictPage() {
  const [matches, setMatches] = useState<LiveMatch[]>([]);
  const [selectedId, setSelectedId] = useState("");
  const [live, setLive] = useState<MatchPrediction | null>(null);
  const [matchError, setMatchError] = useState<string | null>(null);
  const [predictionError, setPredictionError] = useState<string | null>(null);
  const [lastUpdated, setLastUpdated] = useState<Date | null>(null);

  useEffect(() => {
    let active = true;

    async function loadMatches() {
      try {
        const response = await fetch(`${apiBase}/v1/live-prediction/matches`, { cache: "no-store" });
        const payload = await response.json();
        if (!response.ok) throw new Error(payload?.detail ?? "Live match feed unavailable");
        const next = (payload.matches ?? []) as LiveMatch[];
        if (!active) return;
        setMatches(next);
        setMatchError(null);
        setSelectedId((current) => {
          if (current && next.some((match) => match.fixture_id === current)) return current;
          return next[0]?.fixture_id ?? "";
        });
      } catch (error) {
        if (!active) return;
        setMatchError(error instanceof Error ? error.message : "Live match feed unavailable");
      }
    }

    void loadMatches();
    const timer = window.setInterval(() => void loadMatches(), 30000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    if (!selectedId) {
      setLive(null);
      return;
    }

    let active = true;

    async function loadPrediction() {
      try {
        const response = await fetch(
          `${apiBase}/v1/live-prediction/matches/${encodeURIComponent(selectedId)}`,
          { cache: "no-store" },
        );
        const payload = await response.json();
        if (!response.ok) throw new Error(payload?.detail ?? "Live prediction unavailable");
        if (!active) return;
        setLive(payload as MatchPrediction);
        setPredictionError(null);
        setLastUpdated(new Date());
      } catch (error) {
        if (!active) return;
        setPredictionError(error instanceof Error ? error.message : "Live prediction unavailable");
      }
    }

    void loadPrediction();
    const timer = window.setInterval(() => void loadPrediction(), 10000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [selectedId]);

  const selected = useMemo(
    () => matches.find((match) => match.fixture_id === selectedId) ?? null,
    [matches, selectedId],
  );
  const prediction = live?.prediction ?? null;
  const ready = live?.prediction_status === "ready" && prediction !== null;
  const isChase = live?.format === "T20" && live?.innings_no === 2;
  const waitingForNext = live?.prediction_status === "innings_complete_waiting_for_next";
  const inningsComplete = waitingForNext || live?.prediction_status === "innings_complete";

  return (
    <main className="dashboard-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">CI</div>
          <div className="brand-copy">
            <strong>Cricket Intelligence</strong>
            <span>Automatic live innings-total prediction</span>
          </div>
        </div>
        <div className="topbar-actions">
          <a className="soft-pill" href="/competition">System</a>
          <a className="soft-pill" href="/accuracy">Accuracy</a>
          <a className="soft-pill" href="/runtime">Runtime</a>
          <a className="soft-pill" href="/predict/manual">Manual fallback</a>
        </div>
      </header>

      <section className="hero">
        <div className="hero-main">
          <p className="eyebrow">LIVE AUTO MODE</p>
          <h1>Select the match. The active innings is detected automatically.</h1>
          <p className="hero-description">
            Team names, venue, score, overs, recent-ball features and available player context are read from the
            server-side live feed. T20 innings 1 and the validated standard-target T20 innings 2 model are selected
            automatically from the current match state.
          </p>
          <div className="format-row">
            <span className="format-pill active">Live Auto</span>
            <a className="format-pill" href="/predict/manual">Manual</a>
          </div>
        </div>

        <aside className="hero-side">
          <p className="eyebrow">Feed status</p>
          <h2>{matchError ? "Provider unavailable" : `${matches.length} supported live match${matches.length === 1 ? "" : "es"}`}</h2>
          <div className="model-meta">
            <div className="model-row"><span>Inputs</span><span>Automatic</span></div>
            <div className="model-row"><span>Prediction refresh</span><span>10 seconds</span></div>
            <div className="model-row"><span>Match-list refresh</span><span>30 seconds</span></div>
            <div className="model-row"><span>Last update</span><span>{lastUpdated ? lastUpdated.toLocaleTimeString() : "—"}</span></div>
          </div>
        </aside>
      </section>

      <section className="panel" style={{ marginTop: 24 }}>
        <div className="panel-heading">
          <div>
            <h2>Choose live match</h2>
            <p>This is the only normal input required. All model features are derived server-side.</p>
          </div>
          <span className="soft-pill">Auto fetch</span>
        </div>

        {matchError ? (
          <div className="note-banner">{matchError}. Check the server-side live provider configuration and retry.</div>
        ) : null}

        {!matchError && matches.length === 0 ? (
          <div className="premium-empty-state">
            <div className="empty-radar" />
            <div className="empty-copy">
              <strong>No supported match is live right now</strong>
              <span>
                Live T20, ODI and Test fixtures are scanned automatically. When a supported match appears,
                it will be selectable here without refreshing the page.
              </span>
            </div>
            <div className="live-scan-pill">Scanning live feed</div>
          </div>
        ) : null}

        {matches.length > 0 ? (
          <select
            value={selectedId}
            onChange={(event) => setSelectedId(event.target.value)}
            style={{ width: "100%", padding: 14, borderRadius: 12, fontSize: 16 }}
          >
            {matches.map((match) => (
              <option key={match.fixture_id} value={match.fixture_id}>
                {match.format} · {match.local_team} vs {match.visitor_team} · {match.status}
              </option>
            ))}
          </select>
        ) : null}
      </section>

      {predictionError ? (
        <section className="panel" style={{ marginTop: 24 }}>
          <div className="note-banner">{predictionError}</div>
        </section>
      ) : null}

      {live ? (
        <>
          <section className="kpi-grid" aria-label="Automatic live prediction results">
            <div className="metric-card">
              <div className="metric-label">Current score</div>
              <div className="metric-value">{live.score.runs}/{live.score.wickets}</div>
              <div className="metric-note">{live.score.overs} overs · {live.score.legal_balls} legal balls</div>
            </div>
            <div className="metric-card">
              <div className="metric-label">{inningsComplete ? "Innings status" : "Predicted innings total"}</div>
              <div className="metric-value">{inningsComplete ? "Complete" : ready ? prediction.point_prediction.toFixed(0) : "—"}</div>
              <div className="metric-note">
                {waitingForNext
                  ? "Waiting for innings 2 to begin"
                  : inningsComplete
                    ? "No further innings-total prediction is required"
                    : ready
                      ? `Frozen model · innings ${live.innings_no}`
                      : live.prediction_status.replaceAll("_", " ")}
              </div>
            </div>
            <div className="metric-card">
              <div className="metric-label">{waitingForNext ? "Next prediction" : "80% interval"}</div>
              <div className="metric-value">{waitingForNext ? "Innings 2" : ready ? intervalText(prediction.interval_80) : "—"}</div>
              <div className="metric-note">
                {waitingForNext
                  ? "T20 chase model activates after the first legal delivery for a standard target"
                  : "Shown only when supplied by the validated serving contract"}
              </div>
            </div>
            <div className="metric-card">
              <div className="metric-label">Format / innings</div>
              <div className="metric-value">{live.format} · {live.innings_no}</div>
              <div className="metric-note">{live.batting_team} batting</div>
            </div>
          </section>

          <section className="workspace">
            <section className="result-card">
              <div className="result-heading">
                <div>
                  <h2>{live.batting_team} vs {live.bowling_team}</h2>
                  <p>{live.venue ?? selected?.venue ?? "Venue unavailable"} · {live.match_date}</p>
                </div>
                <span className="soft-pill">Innings {live.innings_no} · {live.prediction_status.replaceAll("_", " ")}</span>
              </div>

              <div className="insight-grid">
                <div className="insight-box"><span>Point forecast</span><strong>{ready ? prediction.point_prediction.toFixed(1) : "—"}</strong></div>
                <div className="insight-box"><span>50% interval</span><strong>{ready ? intervalText(prediction.interval_50) : "—"}</strong></div>
                <div className="insight-box"><span>80% interval</span><strong>{ready ? intervalText(prediction.interval_80) : "—"}</strong></div>
                <div className="insight-box"><span>90% interval</span><strong>{ready ? intervalText(prediction.interval_90) : "—"}</strong></div>
                {isChase ? <div className="insight-box"><span>Target</span><strong>{live.target_runs ?? "—"}</strong></div> : null}
                {isChase ? <div className="insight-box"><span>Runs required</span><strong>{live.runs_required ?? "—"}</strong></div> : null}
                <div className="insight-box"><span>Model</span><strong>{prediction?.model_version ?? "—"}</strong></div>
                <div className="insight-box"><span>Context</span><strong>{modelContext(prediction)}</strong></div>
              </div>

              {waitingForNext ? (
                <div className="note-banner">
                  Innings {live.innings_no} is complete at {live.score.runs}/{live.score.wickets}. Waiting for innings 2 to begin. The dashboard will switch automatically when the provider supplies the first legal delivery.
                </div>
              ) : null}
              {live.prediction_status === "innings_complete" ? (
                <div className="note-banner">This innings is complete. The displayed score is final, so no further innings-total forecast is required.</div>
              ) : null}
              {live.prediction_status === "context_refresh_required" ? (
                <div className="note-banner">The model is healthy, but its strict-before-date serving context must be refreshed for {live.match_date}.</div>
              ) : null}
              {live.prediction_status === "waiting_for_validated_checkpoint" ? (
                <div className="note-banner">Test predictions are emitted only at validated checkpoints. Next checkpoint: {live.next_checkpoint_overs ?? "—"} overs.</div>
              ) : null}
              {live.prediction_status === "revised_target_not_supported" ? (
                <div className="note-banner">This T20 chase has a revised/DLS target, which is intentionally outside the frozen innings-2 model contract.</div>
              ) : null}
              {live.prediction_status === "innings_model_unavailable" ? (
                <div className="note-banner">This later innings does not yet have a separately validated production model.</div>
              ) : null}
              {live.detail && ![
                "context_refresh_required",
                "revised_target_not_supported",
                "innings_model_unavailable",
                "innings_complete_waiting_for_next",
                "innings_complete",
              ].includes(live.prediction_status) ? <div className="note-banner">{live.detail}</div> : null}
            </section>

            <section className="panel">
              <div className="panel-heading">
                <div>
                  <h2>Automatically fetched state</h2>
                  <p>No typing required for these fields.</p>
                </div>
              </div>
              <div className="model-meta">
                <div className="model-row"><span>Innings</span><span>{live.innings_no}</span></div>
                <div className="model-row"><span>Batting team</span><span>{live.batting_team}</span></div>
                <div className="model-row"><span>Bowling team</span><span>{live.bowling_team}</span></div>
                <div className="model-row"><span>Venue</span><span>{live.venue ?? selected?.venue ?? "—"}</span></div>
                {isChase ? <div className="model-row"><span>Target</span><span>{live.target_runs ?? "—"}</span></div> : null}
                {isChase ? <div className="model-row"><span>Runs required</span><span>{live.runs_required ?? "—"}</span></div> : null}
                <div className="model-row"><span>Striker</span><span>{live.players.batter ?? "—"}</span></div>
                <div className="model-row"><span>Non-striker</span><span>{live.players.non_striker ?? "—"}</span></div>
                <div className="model-row"><span>Bowler</span><span>{live.players.bowler ?? "—"}</span></div>
                <div className="model-row"><span>Identity mode</span><span>{live.players.identity_status.replaceAll("_", " ")}</span></div>
                <div className="model-row"><span>Match status</span><span>{live.status ?? "live"}</span></div>
              </div>
            </section>
          </section>
        </>
      ) : null}
    </main>
  );
}
