"use client";

import { useEffect, useMemo, useState } from "react";

type RuntimeFormat = {
  format: "T20" | "ODI" | "TEST";
  ready: boolean;
  reason: string;
  model_version?: string;
  feature_count?: number;
  context_before?: string;
  context_as_of?: string;
  prediction_endpoint: string;
  prediction_policy: string;
};

type RuntimeReadiness = {
  status: "ready" | "degraded";
  all_formats_ready: boolean;
  formats: RuntimeFormat[];
  policy: string;
};

const apiBase = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

const formatDetails = {
  T20: {
    title: "T20",
    subtitle: "Validated live innings-total serving contract",
    evidence: "Historical final holdout completed",
  },
  ODI: {
    title: "ODI",
    subtitle: "31-feature Extra Trees production contract",
    evidence: "Frozen model + strict-prior context artifact",
  },
  TEST: {
    title: "Test",
    subtitle: "20-feature checkpoint-only production contract",
    evidence: "Frozen model + strict-prior context artifact",
  },
} as const;

function reasonLabel(reason: string) {
  const labels: Record<string, string> = {
    ready: "Ready",
    artifact_not_configured: "Artifact not configured",
    artifact_unavailable: "Artifact unavailable",
    required_context_unavailable: "Required context unavailable",
    artifact_load_failed: "Artifact load failed",
    runtime_unavailable: "Runtime unavailable",
  };
  return labels[reason] ?? reason.replaceAll("_", " ");
}

export default function RuntimeDashboardPage() {
  const [readiness, setReadiness] = useState<RuntimeReadiness | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;

    async function loadReadiness() {
      try {
        const response = await fetch(`${apiBase}/v1/runtime/readiness`, {
          cache: "no-store",
        });
        if (!response.ok) {
          throw new Error(`readiness request failed with HTTP ${response.status}`);
        }
        const payload = (await response.json()) as RuntimeReadiness;
        if (active) {
          setReadiness(payload);
          setError(null);
        }
      } catch (caught) {
        if (active) {
          setReadiness(null);
          setError(caught instanceof Error ? caught.message : "readiness request failed");
        }
      }
    }

    void loadReadiness();
    return () => {
      active = false;
    };
  }, []);

  const readyCount = useMemo(
    () => readiness?.formats.filter((item) => item.ready).length ?? 0,
    [readiness],
  );

  return (
    <main className="dashboard-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">CI</div>
          <div className="brand-copy">
            <strong>Cricket Intelligence</strong>
            <span>Unified three-format runtime</span>
          </div>
        </div>
        <div className="topbar-actions">
          <span className="soft-pill">T20 · ODI · Test</span>
          <span className={`status-pill ${readiness?.all_formats_ready ? "online" : ""}`}>
            <span className="status-dot" />
            {error
              ? "API unavailable"
              : readiness?.all_formats_ready
                ? "All formats ready"
                : readiness
                  ? "Runtime degraded"
                  : "Checking runtime"}
          </span>
        </div>
      </header>

      <section className="hero">
        <div className="hero-main">
          <p className="eyebrow">Production runtime</p>
          <h1>One service. Three frozen format contracts.</h1>
          <p className="hero-description">
            Runtime readiness is kept separate from historical model performance. Each format
            loads its own validated artifact contract and context, so a failure in one format
            does not hide the status of the others.
          </p>
          <div className="format-row">
            <span className="format-pill active">T20 · Integrated</span>
            <span className="format-pill active">ODI · Integrated</span>
            <span className="format-pill active">Test · Integrated</span>
          </div>
        </div>

        <aside className="hero-side">
          <div>
            <p className="eyebrow">Runtime policy</p>
            <h2>Fail closed, report clearly</h2>
          </div>
          <div className="model-meta">
            <div className="model-row">
              <span>Integrated formats</span>
              <span>3 / 3</span>
            </div>
            <div className="model-row">
              <span>Currently ready</span>
              <span>{readiness ? `${readyCount} / 3` : "Checking"}</span>
            </div>
            <div className="model-row">
              <span>Runtime status</span>
              <span>{error ? "API unavailable" : readiness?.status ?? "Checking"}</span>
            </div>
            <div className="model-row">
              <span>Research tuning</span>
              <span>Not part of this phase</span>
            </div>
          </div>
        </aside>
      </section>

      <section className="kpi-grid" aria-label="Three-format runtime summary">
        <div className="metric-card">
          <div className="metric-label">Formats integrated</div>
          <div className="metric-value">3 / 3</div>
          <div className="metric-note">T20, ODI and Test serving contracts</div>
        </div>
        <div className="metric-card">
          <div className="metric-label">Formats runtime-ready</div>
          <div className="metric-value">{readiness ? `${readyCount} / 3` : "—"}</div>
          <div className="metric-note">Requires loadable configured artifacts</div>
        </div>
        <div className="metric-card">
          <div className="metric-label">ODI contract</div>
          <div className="metric-value">31 features</div>
          <div className="metric-note">Strict-prior player/team/venue context</div>
        </div>
        <div className="metric-card">
          <div className="metric-label">Test contract</div>
          <div className="metric-value">20 features</div>
          <div className="metric-note">20/40/60/80/100-over checkpoints only</div>
        </div>
      </section>

      {error ? (
        <section className="panel" style={{ marginTop: 24 }}>
          <div className="panel-heading">
            <div>
              <h2>Runtime API unavailable</h2>
              <p>
                The dashboard could not load `/v1/runtime/readiness`. Historical integration
                status below remains informational; it is not a substitute for a runtime probe.
              </p>
            </div>
            <span className="soft-pill">{error}</span>
          </div>
        </section>
      ) : null}

      <section className="kpi-grid" aria-label="Per-format runtime readiness">
        {(["T20", "ODI", "TEST"] as const).map((format) => {
          const runtime = readiness?.formats.find((item) => item.format === format);
          const details = formatDetails[format];
          return (
            <article className="metric-card" key={format}>
              <div className="metric-label">{details.subtitle}</div>
              <div className="metric-value">{details.title}</div>
              <div className="model-meta">
                <div className="model-row">
                  <span>Runtime</span>
                  <span>{runtime ? reasonLabel(runtime.reason) : "Checking"}</span>
                </div>
                <div className="model-row">
                  <span>Model version</span>
                  <span>{runtime?.model_version ?? "—"}</span>
                </div>
                <div className="model-row">
                  <span>Context</span>
                  <span>{runtime?.context_before ?? runtime?.context_as_of ?? "—"}</span>
                </div>
                <div className="model-row">
                  <span>Endpoint</span>
                  <span>{runtime?.prediction_endpoint ?? "Configured in API"}</span>
                </div>
              </div>
              <div className="metric-note">{runtime?.prediction_policy ?? details.evidence}</div>
            </article>
          );
        })}
      </section>

      <section className="workspace">
        <section className="panel">
          <div className="panel-heading">
            <div>
              <h2>Research evidence stays frozen</h2>
              <p>
                Runtime integration does not retrain, reselect or recalibrate the validated
                models. Spent final holdouts remain historical evidence only.
              </p>
            </div>
            <span className="soft-pill">Governed</span>
          </div>
          <div className="interval-stack">
            <div className="interval-card">
              <div className="interval-head">
                <span>T20</span>
                <strong>Validated</strong>
              </div>
              <div className="metric-note">Existing serving behavior preserved.</div>
            </div>
            <div className="interval-card">
              <div className="interval-head">
                <span>ODI</span>
                <strong>Integrated</strong>
              </div>
              <div className="metric-note">
                Frozen 31-feature model with date-scoped strict-prior context.
              </div>
            </div>
            <div className="interval-card">
              <div className="interval-head">
                <span>Test</span>
                <strong>Integrated</strong>
              </div>
              <div className="metric-note">
                Frozen 20-feature model; serving is restricted to validated checkpoints.
              </div>
            </div>
          </div>
        </section>

        <section className="result-card">
          <div className="result-heading">
            <div>
              <h2>Serving rules remain format-specific</h2>
              <p>Unified routing does not flatten important differences between formats.</p>
            </div>
          </div>
          <div className="interval-stack">
            <div className="interval-card">
              <div className="interval-head">
                <span>T20</span>
                <strong>Live contract</strong>
              </div>
              <div className="metric-note">
                Uses the existing validated T20 live bundle and required historical/player context.
              </div>
            </div>
            <div className="interval-card">
              <div className="interval-head">
                <span>ODI</span>
                <strong>Point + checkpoint uncertainty</strong>
              </div>
              <div className="metric-note">
                Point forecasts may be served at legal-ball states; calibrated intervals remain
                limited to the frozen ODI checkpoints.
              </div>
            </div>
            <div className="interval-card">
              <div className="interval-head">
                <span>Test</span>
                <strong>Checkpoint only</strong>
              </div>
              <div className="metric-note">
                Predictions are accepted only at 20, 40, 60, 80 and 100 completed overs.
              </div>
            </div>
          </div>
          <div className="note-banner">
            Runtime readiness is not a model-accuracy claim. Historical performance remains tied
            to its original holdout, checkpoint and tolerance definitions.
          </div>
        </section>
      </section>
    </main>
  );
}
