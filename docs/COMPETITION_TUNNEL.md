# Competition demo without cloud hosting

This is the fallback deployment path when the private GitHub repository cannot be fetched by a hosting provider or when the frozen production artifacts are too large for a free cloud instance.

## Architecture

The real application stays on the presentation laptop:

1. FastAPI loads the exact frozen T20, ODI and Test artifacts locally.
2. Next.js serves the competition dashboard on `127.0.0.1:3000`.
3. Next.js proxies `/v1/*` to the local FastAPI service on `127.0.0.1:8000`.
4. Cloudflare Quick Tunnel publishes only the Next.js port through a temporary HTTPS URL.

The model artifacts, SQLite live-evidence database, and private GitHub repository remain on the local machine.

## One-time preparation

Run from the repository root on Windows PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\prepare_college_demo.ps1
```

This prepares the Python environment, frontend dependencies, exact frozen artifacts, and model contexts.

## Competition-day command

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_competition_tunnel.ps1
```

The launcher now supports two Quick Tunnel transports without changing the application or model runtime:

- If `cloudflared` is already installed, it uses Cloudflare's standard `cloudflared tunnel --url ...` Quick Tunnel path.
- Otherwise it falls back to `npx wrangler@latest tunnel quick-start ...`, so a separate Cloudflare account or domain is still not required.

This gives the competition launcher a second transport path if one local tunnel client is unavailable or changes behavior.

The command performs the following checks before giving you a public URL:

- all six required model/context paths exist;
- FastAPI responds;
- real T20, ODI and Test smoke predictions pass;
- the Next.js same-origin `/v1/*` proxy responds;
- the temporary HTTPS tunnel starts;
- `/competition` is reachable through the tunnel;
- `/v1/runtime/readiness` is reachable through the same public hostname.

If any check fails, the script stops instead of presenting a false-ready state.

## Pages to show the examiner

The generated URL will look like:

```text
https://<random-name>.trycloudflare.com
```

Recommended order:

1. `/competition` — combined examiner-facing dashboard
2. `/accuracy` — frozen historical T20/ODI/Test evidence
3. `/runtime` — real local model readiness
4. `/predict` — live model-backed innings-total prediction
5. `/live-evaluation` — prospective future-match evidence journal

## Security and privacy

`demo_assets/` is ignored by Git. The reconstructed model binaries, local context files, tunnel logs, and live-evaluation database must not be committed.

The Quick Tunnel URL is temporary. Closing the tunnel process makes the public URL stop working. It is intended for demonstrations and testing, not permanent production hosting.

## Why this solves the hosting problem

The frozen T20 artifact is several gigabytes, and the full three-format runtime needs materially more disk and memory than typical free web-service plans provide. This design uses the laptop for model storage and inference while still giving the examiner a normal HTTPS dashboard link.

It also avoids making the private research repository public solely for deployment.