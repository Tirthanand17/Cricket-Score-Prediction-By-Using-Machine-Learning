# Live provider resilience — 2026-09-19

Observed failure: serving contexts prepared successfully for 2026-09-19 and all model runtimes were ready, but `/v1/live-prediction/matches` returned HTTP 502. The Codespaces launcher then exited before starting the frontend.

This change keeps prediction/model behavior unchanged while making live discovery more resilient:

- Try the authoritative `/livescores/now` endpoint first.
- If one Sportmonks discovery endpoint fails, continue to the next configured fallback instead of failing the whole request immediately.
- Keep diagnostics sanitized: paths, counts and provider-error messages only; never tokens or request URLs.
- If every discovery path fails, surface one provider error to the API rather than silently reporting zero matches.
- Do not make the dashboard launcher exit only because the provider is temporarily unavailable. Start the frontend/backend and show the provider as degraded so the system remains inspectable and can recover on subsequent frontend refreshes.

This is an availability/recovery change only. It does not alter frozen model artifacts, feature definitions, innings routing, calibration or prediction values.
