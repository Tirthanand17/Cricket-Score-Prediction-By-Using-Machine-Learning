"use client";

import { useEffect, useMemo, useState } from "react";

type RuntimeFormat = {
  format: "T20" | "ODI" | "TEST";
  ready: boolean;
  reason: string;
  model_version?: string;
  context_before?: string;
  context_as_of?: string;
};

type RuntimeReadiness = {
  status: "ready" | "degraded";
  all_formats_ready: boolean;
  formats: RuntimeFormat[];
};

type LiveSummary = {
  captured_predictions: number;
  resolved_predictions: number;
  unresolved_predictions: number;
  mae: number | null;
  rmse: number | null;
  within_20_runs: number | null;
  within_30_runs: number | null;
  claim_status: string;
};

const apiBase = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const minimumLiveEvidence = 30;

const historical = [
  {
    format: "T20",
    checkpoint: "18 overs",
    mae: "5.75 runs",
    tolerance: "99.34% within ±20",
    sample: "1,067 independent matches",
  },
  {
    format: "ODI",
    checkpoint: "45 overs",
    mae: "10.82 runs",
    tolerance: "96.20% within ±30",
    sample: "237 eligible matches",
  },
  {
    format: "Test",
    checkpoint: "100 overs",
    mae: "46.08 runs",
    tolerance: "Checkpoint-validated",
    sample: "31 eligible matches",
  },
] as const;

function pct(value: number | null) {
  return value === null ? "—" : `${(value * 100).toFixed(1)}%`;
}

export default function CompetitionDashboardPage() {
  const [runtime, setRuntime] = useState<RuntimeReadiness | null>(null);
  const [live, setLive] = useState<LiveSummary | null>(null);
  const [apiConnected, setApiConnected] = useState(false);

  useEffect(() => {
    let active = true;

    async function load() {
      try {
        const [runtimeResponse, liveResponse] = await Promise.all([
          fetch(`${apiBase}/v1/runtime/readiness`, { cache: "no-store" }),
          fetch(`${apiBase}/v1/live-evaluation/summary`, { cache: "no-store" }),
        ]);
        if (!runtimeResponse.ok || !liveResponse.ok) {
          throw new Error("API unavailable");
        }
        const runtimePayload = (await runtimeResponse.json()) as RuntimeReadiness;
        const livePayload = (await liveResponse.json()) as LiveSummary;
        if (active) {
          setRuntime(runtimePayload);
          setLive(livePayload);
          setApiConnected(true);
        }
      } catch {
        if (active) {
          setRuntime(null);
          setLive(null);
          setApiConnected(false);
        }
      }
    }

    void load();
    const timer = window.setInterval(() => void load(), 15000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, []);

  const readyCount = useMemo(
    () => runtime?.formats.filter((item) => item.ready).length ?? 0,
    [runtime],
  );
  const resolved = live?.resolved_predictions ?? 0;
  const remaining = Math.max(0, minimumLiveEvidence - resolved);

  return (
    <main className="dashboard-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">CI</div>
          <div className="brand-copy">
            <strong>Cricket Intelligence</strong>
            <span>Competition dashboard</span>
          </div>
        </div>
        <div className="topbar-actions">
          <a className="soft-pill" href="/accuracy">Accuracy evidence</a>
          <a className="soft-pill" href="/runtime">Runtime</a>
          <a className="soft-pill" href="/live-evaluation">Live evidence</a>
          <a className="soft-pill" href="/predict/manual">Try a prediction</a>
          <a className="soft-pill" href="/predict">Live matches</a>
        </div>
      </header>

      <section className="hero">
        <div className="hero-main">
          <p className="eyebrow">Advanced college competition build</p>
          <h1>Historical evidence, real runtime status and prospective testing in one view.</h1>
          <p className="hero-description">
            The project keeps three things separate: frozen historical evaluation, deployable
            model readiness, and genuinely future live evidence. That makes every result on this
            page auditable and avoids presenting replayed data as live performance.
          </p>
          <div className="format-row">
            <span className="format-pill active">T20</span>
            <span className="format-pill active">ODI</span>
            <span className="format-pill active">Test</span>
          </div>
        </div>
        <aside className="hero-side">
          <p className="eyebrow">System status</p>
          <h2>{apiConnected ? "Model API connected" : "Historical dashboard ready"}</h2>
          <div className="model-meta">
            <div className="model-row"><span>Repository</span><span>Private</span></div>
            <div className="model-row"><span>Frontend</span><span>Competition-ready</span></div>
            <div className="model-row"><span>Runtime-ready</span><span>{apiConnected ? `${readyCount}/3` : "API not connected"}</span></div>
            <div className="model-row"><span>Prospective cohort</span><span>{apiConnected ? `${resolved}/${minimumLiveEvidence}` : "Awaiting API"}</span></div>
          </div>
        </aside>
      </section>

      {!apiConnected ? (
        <section className="panel" style={{ marginTop: 24 }}>
          <div className="panel-heading">
            <div>
              <h2>Hosted API not connected</h2>
              <p>
                Verified historical results below remain available. Runtime and prospective
                metrics intentionally stay unavailable until a model-backed API is connected.
              </p>
            </div>
            <span className="soft-pill">No fabricated live data</span>
          </div>
        </section>
      ) : null}

      <section className="kpi-grid" aria-label="Competition headline results">
        <div className="metric-card">
          <div className="metric-label">T20 · 18 overs</div>
          <div className="metric-value">5.75 runs</div>
          <div className="metric-note">99.34% within ±20 · 1,067 matches</div>
        </div>
        <div className="metric-card">
          <div className="metric-label">ODI · 45 overs</div>
          <div className="metric-value">10.82 runs</div>
          <div className="metric-note">96.20% within ±30 · 237 matches</div>
        </div>
        <div className="metric-card">
          <div className="metric-label">Test · 100 overs</div>
          <div className="metric-value">46.08 runs</div>
          <div className="metric-note">Validated checkpoint · 31 matches</div>
        </div>
        <div className="metric-card">
          <div className="metric-label">Prospective evidence</div>
          <div className="metric-value">{apiConnected ? `${resolved}/${minimumLiveEvidence}` : "—"}</div>
          <div className="metric-note">{apiConnected ? `${remaining} more resolved predictions to primary claim gate` : "Connect model API to display real future-match results"}</div>
        </div>
      </section>

      <section className="workspace">
        <section className="panel">
          <div className="panel-heading">
            <div>
              <h2>Best verified historical checkpoints</h2>
              <p>Use these exact claims in the demo; they retain checkpoint and sample context.</p>
            </div>
            <span className="soft-pill">Frozen evidence</span>
          </div>
          <div className="interval-stack">
            {historical.map((item) => (
              <div className="interval-card" key={item.format}>
                <div className="interval-head"><span>{item.format} · {item.checkpoint}</span><strong>{item.mae}</strong></div>
                <div className="model-row"><span>Tolerance</span><span>{item.tolerance}</span></div>
                <div className="model-row"><span>Evaluation sample</span><span>{item.sample}</span></div>
              </div>
            ))}
          </div>
        </section>

        <section className="result-card">
          <div className="result-heading">
            <div>
              <h2>Prospective live campaign</h2>
              <p>Only predictions captured before the innings result count toward this section.</p>
            </div>
            <span className="soft-pill">{apiConnected ? live?.claim_status ?? "collecting" : "API offline"}</span>
          </div>
          <div className="insight-grid">
            <div className="insight-box"><span>Captured</span><strong>{apiConnected ? live?.captured_predictions ?? 0 : "—"}</strong></div>
            <div className="insight-box"><span>Resolved</span><strong>{apiConnected ? resolved : "—"}</strong></div>
            <div className="insight-box"><span>Pending</span><strong>{apiConnected ? live?.unresolved_predictions ?? 0 : "—"}</strong></div>
            <div className="insight-box"><span>MAE</span><strong>{apiConnected && live?.mae !== null ? `${live?.mae?.toFixed(2)} runs` : "—"}</strong></div>
            <div className="insight-box"><span>RMSE</span><strong>{apiConnected && live?.rmse !== null ? `${live?.rmse?.toFixed(2)} runs` : "—"}</strong></div>
            <div className="insight-box"><span>Within ±20</span><strong>{apiConnected ? pct(live?.within_20_runs ?? null) : "—"}</strong></div>
            <div className="insight-box"><span>Within ±30</span><strong>{apiConnected ? pct(live?.within_30_runs ?? null) : "—"}</strong></div>
            <div className="insight-box"><span>Primary claim gate</span><strong>{apiConnected ? `${resolved}/${minimumLiveEvidence}` : "—"}</strong></div>
          </div>
          <div className="note-banner">
            Historical checkpoint performance and prospective live performance are intentionally
            separated. Replaying an old match cannot increase the live sample count.
          </div>
        </section>
      </section>

      <section className="workspace">
        <section className="panel">
          <div className="panel-heading"><div><h2>Runtime readiness</h2><p>Actual loader probes when a backend is connected.</p></div><span className="soft-pill">{apiConnected ? runtime?.status ?? "checking" : "not connected"}</span></div>
          <div className="interval-stack">
            {(["T20", "ODI", "TEST"] as const).map((format) => {
              const item = runtime?.formats.find((entry) => entry.format === format);
              return (
                <div className="interval-card" key={format}>
                  <div className="interval-head"><span>{format}</span><strong>{apiConnected ? (item?.ready ? "READY" : "NOT READY") : "API OFFLINE"}</strong></div>
                  <div className="model-row"><span>Reason</span><span>{apiConnected ? item?.reason ?? "—" : "Backend not connected"}</span></div>
                  <div className="model-row"><span>Model version</span><span>{apiConnected ? item?.model_version ?? "—" : "—"}</span></div>
                  <div className="model-row"><span>Context</span><span>{apiConnected ? item?.context_before ?? item?.context_as_of ?? "—" : "—"}</span></div>
                </div>
              );
            })}
          </div>
        </section>

        <section className="panel">
          <div className="panel-heading"><div><h2>Competition explanation</h2><p>The strongest concise story for an examiner.</p></div></div>
          <div className="model-meta">
            <div className="model-row"><span>Historical validation</span><span>Chronological holdouts</span></div>
            <div className="model-row"><span>Leakage control</span><span>Strict-prior contexts</span></div>
            <div className="model-row"><span>Production</span><span>Format-specific frozen models</span></div>
            <div className="model-row"><span>Future proof</span><span>Prospective immutable evidence journal</span></div>
          </div>
          <div className="note-banner">
            Recommended statement: “The system reports MAE, tolerance hit rates and interval
            coverage instead of a generic accuracy percentage, and it separately validates new
            future matches prospectively.”
          </div>
        </section>
      </section>
    </main>
  );
}
