"use client";

import { useCallback, useEffect, useMemo, useState } from "react";

type CricketFormat = "ALL" | "T20" | "ODI" | "TEST";

type LiveSummary = {
  protocol: string;
  cricket_format: string | null;
  checkpoint_label: string | null;
  captured_predictions: number;
  resolved_predictions: number;
  unresolved_predictions: number;
  mae: number | null;
  rmse: number | null;
  median_absolute_error: number | null;
  within_10_runs: number | null;
  within_20_runs: number | null;
  within_30_runs: number | null;
  interval_50_coverage: number | null;
  interval_50_observations: number;
  interval_80_coverage: number | null;
  interval_80_observations: number;
  interval_90_coverage: number | null;
  interval_90_observations: number;
  claim_status: string;
};

type LiveRecord = {
  id: string;
  created_at_utc: string;
  provider: string;
  provider_fixture_id: string;
  cricket_format: string;
  checkpoint_label: string;
  legal_balls: number;
  current_runs: number;
  current_wickets: number;
  model_version: string;
  point_prediction: number;
  prediction_sha256: string;
  provider_identity_status: string;
  actual_total: number | null;
  resolved_at_utc: string | null;
  outcome_source: string | null;
};

const apiBase = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const minimumPrimaryEvidence = 30;

function metric(value: number | null, digits = 2): string {
  return value === null ? "—" : value.toFixed(digits);
}

function percent(value: number | null): string {
  return value === null ? "—" : `${(value * 100).toFixed(1)}%`;
}

export default function LiveEvaluationPage() {
  const [format, setFormat] = useState<CricketFormat>("ALL");
  const [summary, setSummary] = useState<LiveSummary | null>(null);
  const [records, setRecords] = useState<LiveRecord[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [lastRefresh, setLastRefresh] = useState<string | null>(null);

  const load = useCallback(async () => {
    const query = format === "ALL" ? "" : `?cricket_format=${format}`;
    try {
      const [summaryResponse, recordsResponse] = await Promise.all([
        fetch(`${apiBase}/v1/live-evaluation/summary${query}`, { cache: "no-store" }),
        fetch(`${apiBase}/v1/live-evaluation/records${query}`, { cache: "no-store" }),
      ]);
      if (!summaryResponse.ok || !recordsResponse.ok) {
        throw new Error("Live-evaluation API is unavailable");
      }
      setSummary((await summaryResponse.json()) as LiveSummary);
      setRecords((await recordsResponse.json()) as LiveRecord[]);
      setLastRefresh(new Date().toLocaleTimeString());
      setError(null);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Unable to load live evidence");
    }
  }, [format]);

  useEffect(() => {
    void load();
    const timer = window.setInterval(() => void load(), 15000);
    return () => window.clearInterval(timer);
  }, [load]);

  const remaining = useMemo(() => {
    const resolved = summary?.resolved_predictions ?? 0;
    return Math.max(0, minimumPrimaryEvidence - resolved);
  }, [summary?.resolved_predictions]);

  return (
    <main className="dashboard-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">LE</div>
          <div className="brand-copy">
            <strong>Prospective Live Evidence</strong>
            <span>Genuinely unseen innings-total evaluation</span>
          </div>
        </div>
        <div className="topbar-actions">
          <a className="soft-pill" href="/accuracy">Historical evidence</a>
          <a className="soft-pill" href="/predict">Predict</a>
          <button className="soft-pill" type="button" onClick={() => void load()}>
            Refresh
          </button>
        </div>
      </header>

      <section className="hero">
        <div className="hero-main">
          <p className="eyebrow">Prospective protocol</p>
          <h1>Prove model performance on matches the model has never seen.</h1>
          <p className="hero-description">
            Each prediction is timestamped and hashed before the innings finishes. The final
            score is attached later exactly once. This keeps live competition evidence separate
            from historical model development and prevents result editing after the fact.
          </p>
          <div className="format-row">
            {(["ALL", "T20", "ODI", "TEST"] as const).map((option) => (
              <button
                key={option}
                type="button"
                className={`format-pill ${format === option ? "active" : ""}`}
                onClick={() => setFormat(option)}
              >
                {option === "ALL" ? "All formats" : option === "TEST" ? "Test" : option}
              </button>
            ))}
          </div>
        </div>
        <aside className="hero-side">
          <p className="eyebrow">Primary live claim gate</p>
          <h2>{summary?.claim_status === "primary_live_evidence_ready" ? "Ready" : "Collecting evidence"}</h2>
          <div className="model-meta">
            <div className="model-row"><span>Minimum resolved</span><span>{minimumPrimaryEvidence}</span></div>
            <div className="model-row"><span>Resolved now</span><span>{summary?.resolved_predictions ?? 0}</span></div>
            <div className="model-row"><span>Still needed</span><span>{remaining}</span></div>
            <div className="model-row"><span>Last refresh</span><span>{lastRefresh ?? "—"}</span></div>
          </div>
        </aside>
      </section>

      {error ? <div className="error-banner">{error}</div> : null}

      <section className="workspace">
        <section className="panel">
          <div className="panel-heading">
            <div>
              <h2>Live evaluation metrics</h2>
              <p>Regression metrics and tolerance rates from resolved prospective predictions only.</p>
            </div>
            <span className="soft-pill">{format === "ALL" ? "All formats" : format}</span>
          </div>

          <div className="insight-grid">
            <div className="insight-box"><span>Captured</span><strong>{summary?.captured_predictions ?? 0}</strong></div>
            <div className="insight-box"><span>Resolved</span><strong>{summary?.resolved_predictions ?? 0}</strong></div>
            <div className="insight-box"><span>Pending outcome</span><strong>{summary?.unresolved_predictions ?? 0}</strong></div>
            <div className="insight-box"><span>MAE</span><strong>{metric(summary?.mae ?? null)} runs</strong></div>
            <div className="insight-box"><span>RMSE</span><strong>{metric(summary?.rmse ?? null)} runs</strong></div>
            <div className="insight-box"><span>Median error</span><strong>{metric(summary?.median_absolute_error ?? null)} runs</strong></div>
            <div className="insight-box"><span>Within ±10</span><strong>{percent(summary?.within_10_runs ?? null)}</strong></div>
            <div className="insight-box"><span>Within ±20</span><strong>{percent(summary?.within_20_runs ?? null)}</strong></div>
            <div className="insight-box"><span>Within ±30</span><strong>{percent(summary?.within_30_runs ?? null)}</strong></div>
            <div className="insight-box"><span>90% interval coverage</span><strong>{percent(summary?.interval_90_coverage ?? null)}</strong></div>
          </div>

          <div className="note-banner">
            {summary?.claim_status === "primary_live_evidence_ready"
              ? "The preregistered minimum live sample has been reached. Report these values with the format/checkpoint and sample size."
              : `Primary live-performance claims remain provisional until ${remaining} more resolved prediction${remaining === 1 ? "" : "s"} are collected.`}
          </div>
        </section>

        <section className="result-card">
          <div className="result-heading">
            <div>
              <h2>Immutable live journal</h2>
              <p>Newest prediction captures first. Hashes provide audit evidence.</p>
            </div>
          </div>
          {records.length === 0 ? (
            <div className="result-empty">
              <div>
                <div className="empty-visual">◌</div>
                <h3>No prospective predictions yet</h3>
                <p>Capture a real match state before the first innings ends to begin live evidence.</p>
              </div>
            </div>
          ) : (
            <div className="interval-stack">
              {records.slice(0, 12).map((record) => {
                const errorRuns = record.actual_total === null
                  ? null
                  : Math.abs(record.point_prediction - record.actual_total);
                return (
                  <div className="interval-card" key={record.id}>
                    <div className="interval-head">
                      <span>{record.cricket_format} · {record.checkpoint_label}</span>
                      <strong>{record.point_prediction.toFixed(1)} runs</strong>
                    </div>
                    <p className="helper">
                      State {record.current_runs}/{record.current_wickets} after {record.legal_balls} legal balls · {new Date(record.created_at_utc).toLocaleString()}
                    </p>
                    <p className="helper">
                      {record.actual_total === null
                        ? "Outcome pending"
                        : `Actual ${record.actual_total} · absolute error ${errorRuns?.toFixed(1)} runs`}
                    </p>
                    <p className="helper">Prediction SHA-256: {record.prediction_sha256}</p>
                  </div>
                );
              })}
            </div>
          )}
        </section>
      </section>
    </main>
  );
}
