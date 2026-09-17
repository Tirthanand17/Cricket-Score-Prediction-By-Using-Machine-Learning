# Live fixture discovery hardening — 2026-09-17

A real India vs Afghanistan T20I was live while the dashboard returned zero supported matches. The existing Sportmonks adapter queried only `/livescores`, consumed only the first response page, and relied only on the fixture `type` field.

This change hardens discovery without changing prediction models:

- use `/livescores/now` as the primary in-play endpoint;
- fall back to `/livescores` and keep only live-status fixtures;
- follow Sportmonks pagination with a bounded page limit;
- accept supported format identity from either fixture `type` or included league code/name;
- de-duplicate fixtures across discovery paths;
- expose sanitized discovery diagnostics (counts/path/reason) to the frontend, never credentials;
- preserve `SPORTMONKS_LIVE_PATH` as an explicit single-path override.

If both provider endpoints return zero raw fixtures while an external match is known to be live, the likely remaining cause is Sportmonks plan/league coverage rather than frontend filtering. The diagnostics make that distinction visible.
