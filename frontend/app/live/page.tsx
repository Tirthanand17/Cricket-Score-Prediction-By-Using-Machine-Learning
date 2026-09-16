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
  uncertainty_status?: string;
  uncertainty_checkpoint?: string | null;
};

type MatchPrediction = {
  provider: string;
  fixture_id: string;
  format: "T20" | "ODI" | "TEST";
  status?: string | null;
  match_date: string;
  batting_team: string;
  bowling_team: string;
  venue?: string | null;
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
  next_checkpoint_legal_balls?: number | null;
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

export default function LivePredictionPage() {
  const [matches, setMatches] = useState<LiveMatch[]>([]);
  const [selectedId, setSelectedId] = useState<string>("");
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
        setSelectedId((current) => current || next[0]?.fixture_id || "");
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
        const response = await fetch(`${apiBase}/v1/live-prediction/matches/${encodeURIComponent(selectedId)}`, {
          cache: "no-store",
        });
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

  return (
    <main className="dashboard-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">CI</div>
          <div className="brand-copy">
            <strong>Cricket Intelligence</strong>
            <span>Live innings-total analytics</span>
          </div>
        </div>
        <div className="topbar-actions">
          <a className="soft-pill" href="/competition">System</a>
          <a className="soft-pill" href="/accuracy">Accuracy</a>
          <a className="soft-pill" href="/runtime">Runtime</a>
          <a className="soft-pill" href="/predict">Manual predict</a>
        </div>
      </header>

      <section className="hero">
        <div className="hero-main">
          <p className="eyebrow">REAL-TIME MODEL OUTPUT</p>
          <h1>Live cricket state in. Frozen model prediction out.</h1>
          <p className="hero-description">
            Select a live T20, ODI or Test match. The server reads ball-by-ball state,
            derives the validated model inputs, and refreshes the first-innings total forecast automatically.
          </p>
        </div>
        <aside className="hero-side">
          <p className="eyebrow">Feed status</p>
          <h2>{matchError ? "Provider unavailable" : `${matches.length} supported live match${matches.length === 1 ? "" : "es"}`}</h2>
          <div className="model-meta">
            <div className="model-row"><span>Provider</span><span>Server-side</span></div>
            <div className="model-row"><span>Refresh</span><span>10 seconds</span></div>
            <div className="model-row"><span>Last model update</span><span>{lastUpdated ? lastUpdated.toLocaleTimeString() : "—"}</span></div>
          </div>
        </aside>
      </section>

      <section className="panel" style={{ marginTop: 24 }}>
        <div className="panel-heading">
          <div>
            <h2>Live match</h2>
            <p>Only T20, ODI and Test fixtures supported by the validated runtime are shown.</p>
          </div>
        </div>
        {matchError ? <div className="note-banner">{matchError}. Configure the server-side live cricket API token and retry.</div> : null}
        {!matchError && matches.length === 0 ? <div className="note-banner">No supported live first-innings match is available right now.</div> : null}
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

      {predictionError ? <section className="panel" style={{ marginTop: 24 }}><div className="note-banner">{predictionError}</div></section> : null}

      {live ? (
        <>
          <section className="kpi-grid" aria-label="Live match prediction results">
            <div className="metric-card">
              <div className="metric-label">Current score</div>
              <div className="metric-value">{live.score.runs}/{live.score.wickets}</div>
              <div className="metric-note">{live.score.overs} overs · {live.score.legal_balls} legal balls</div>
            </div>
            <div className="metric-card">
              <div className="metric-label">Predicted innings total</div>
              <div className="metric-value">{ready ? prediction.point_prediction.toFixed(0) : "—"}</div>
              <div className="metric-note">{ready ? "Frozen production model" : live.prediction_status.replaceAll("_", " ")}</div>
            </div>
            <div className="metric-card">
              <div className="metric-label">80% interval</div>
              <div className="metric-value">{ready ? intervalText(prediction.interval_80) : "—"}</div>
              <div className="metric-note">Shown only when the serving contract supplies it</div>
            </div>
            <div className="metric-card">
              <div className="metric-label">Format</div>
              <div className="metric-value">{live.format}</div>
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
                <span className="soft-pill">{live.prediction_status.replaceAll("_", " ")}</span>
              </div>
              <div className="insight-grid">
                <div className="insight-box"><span>Point forecast</span><strong>{ready ? prediction.point_prediction.toFixed(1) : "—"}</strong></div>
                <div className="insight-box"><span>50% interval</span><strong>{ready ? intervalText(prediction.interval_50) : "—"}</strong></div>
                <div className="insight-box"><span>80% interval</span><strong>{ready ? intervalText(prediction.interval_80) : "—"}</strong></div>
                <div className="insight-box"><span>90% interval</span><strong>{ready ? intervalText(prediction.interval_90) : "—"}</strong></div>
                <div className="insight-box"><span>Model</span><strong>{prediction?.model_version ?? "—"}</strong></div>
                <div className="insight-box"><span>Context before</span><strong>{modelContext(prediction)}</strong></div>
              </div>
              {live.prediction_status === "context_refresh_required" ? (
                <div className="note-banner">The model is healthy, but its strict-before-date serving context must be refreshed for {live.match_date}. Run the live-dashboard preparation command for this match date.</div>
              ) : null}
              {live.prediction_status === "waiting_for_validated_checkpoint" ? (
                <div className="note-banner">Test predictions are deliberately emitted only at validated checkpoints. Next checkpoint: {live.next_checkpoint_overs ?? "—"} overs.</div>
              ) : null}
              {live.detail && live.prediction_status !== "context_refresh_required" ? <div className="note-banner">{live.detail}</div> : null}
            </section>

            <section className="panel">
              <div className="panel-heading"><div><h2>Observed live state</h2><p>Inputs come from the server-side ball-by-ball feed.</p></div></div>
              <div className="model-meta">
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
