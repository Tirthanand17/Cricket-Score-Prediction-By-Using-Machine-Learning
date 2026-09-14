# Data Sources and Snapshot Policy

## Primary source: Cricsheet

Cricsheet is the canonical public source for ball-by-ball match data in this project.

Use JSON rather than legacy YAML/CSV because JSON is Cricsheet's primary format and contains structured player lists, stable registry identifiers, match metadata, and delivery information.

Initial T20 scope:

1. T20 Internationals — primary evaluation domain.
2. IPL, BBL, PSL, CPL, SA20, T20 Blast, Syed Mushtaq Ali Trophy — optional expansion domains after compatibility checks.
3. Do not blindly mix international and domestic cricket without `competition` and `team_type` features and domain-specific evaluation.

Official resources:

- Downloads: https://cricsheet.org/downloads/
- Match data overview: https://cricsheet.org/matches/
- JSON specification: https://cricsheet.org/format/json/
- Player Register: https://cricsheet.org/register/

## Player identity

Use the stable Cricsheet person identifier as the project player key. Never use display names as primary keys because names and spellings can vary across sources and seasons.

## Optional weather source

Historical weather is an enrichment layer, not a required dependency.

Preferred source:

- Open-Meteo Historical Weather API: https://open-meteo.com/en/docs/historical-weather-api
- Open-Meteo Historical Forecast API: https://open-meteo.com/en/docs/historical-forecast-api

Candidate variables:

- temperature
- relative humidity
- precipitation
- surface / sea-level pressure
- wind speed and direction
- cloud cover

Weather features must be joined using venue coordinates and match-local timestamps and must never use observations from after the prediction timestamp.

## Immutable snapshot policy

Every ingestion run creates a versioned snapshot rather than overwriting training data.

Suggested layout:

```text
data/raw/cricsheet/<snapshot-id>/
  source_manifest.json
  archives/

data/raw/register/<snapshot-id>/
  source_manifest.json
  people.csv
  names.csv
```

`source_manifest.json` should include:

- source URL
- retrieval timestamp in UTC
- source/license note
- archive filename
- SHA-256 checksum
- parser schema version
- project git commit when processed

Raw snapshots are immutable. Corrections are represented by a newer snapshot.

## Training snapshot policy

A model run must record:

- raw source snapshot IDs
- normalized dataset version
- feature-pipeline version
- chronological train/validation/test date boundaries
- code commit SHA
- random seeds where applicable
- package lock / environment information

This is required before a model can be promoted.

## Exclusions and special handling

Explicitly flag or exclude from the first baseline until separately validated:

- abandoned or no-result matches
- super overs
- rain-reduced / revised-target innings where metadata is incomplete
- DLS/revised chase targets from a first-innings training task
- innings with data-quality failures
- non-standard balls-per-over eras unless the parser supports them

Rain-reduced limited-overs matches can later be included when scheduled/revised innings length is known and passed into the feature pipeline instead of assuming 20 or 50 overs.

## Licensing and attribution

Cricsheet's Register is published under the Open Data Commons Attribution License. Preserve attribution and source/license metadata in the repository and any public deployment. Check the applicable source terms before production redistribution of derived datasets.
