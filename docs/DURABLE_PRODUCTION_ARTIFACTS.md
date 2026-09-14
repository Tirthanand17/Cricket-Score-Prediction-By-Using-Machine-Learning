# Durable Production Artifacts

## Purpose

The validated T20, ODI and Test serving artifacts were originally preserved as GitHub Actions artifacts. Those artifacts are temporary: the repository's source lock records their exact IDs, sizes, SHA-256 digests, workflow identities and expiry timestamps.

This durability phase does **not** retrain, compress, convert, reselect, recalibrate or otherwise change any model file. It only repackages the exact GitHub Actions artifact ZIP byte stream into release-safe transport parts.

## Frozen source lock

The authoritative source identity is:

- `config/durable_artifact_source_lock.json`

The lock is checked against the existing T20 final-evaluation lock and the ODI/Test production-artifact records before any release preparation is allowed.

## Release transport policy

GitHub release assets must each be under 2 GiB. This project uses a stricter `1,900,000,000` byte maximum from the source lock.

The T20 Actions artifact is about 4.69 GB, so its ZIP must be split into multiple transport parts. ODI and Test currently fit in a single part, but they use the same manifest protocol for consistency.

Each `*.manifest.json` records:

- original Actions artifact ZIP size and SHA-256;
- ordered release-part filenames;
- exact byte size of every part;
- SHA-256 of every part;
- maximum allowed part size.

`release-index.json` then binds all three part manifests back to the committed source lock.

## Safety and publication rule

`.github/workflows/prepare-durable-production-artifacts.yml` is `workflow_dispatch` only.

Its default mode is `preflight`, which validates repository evidence and current GitHub artifact metadata without creating any release.

The `create-draft-release` mode additionally requires the exact confirmation phrase stored in the source lock. Even then, the workflow creates a **draft GitHub Release only**. It contains no command that publishes the draft. For a public repository, a human with repository permission must separately review and publish the draft in GitHub if public distribution is actually wanted.

The workflow also refuses to overwrite an existing release tag.

## Verification and reconstruction

After downloading all parts for one format, verify them without reconstructing a file:

```bash
python scripts/durable_artifact_parts.py verify \
  --manifest t20.manifest.json \
  --parts-dir .
```

To reconstruct the original GitHub Actions artifact ZIP while verifying every byte:

```bash
python scripts/durable_artifact_parts.py verify \
  --manifest t20.manifest.json \
  --parts-dir . \
  --reconstructed-output t20-actions-artifact.zip
```

The command succeeds only if every part hash/size matches and the concatenated byte stream exactly reproduces the original locked Actions-artifact SHA-256 and size.

## Research governance

Durable storage does not reopen any historical holdout. The T20, ODI and Test frozen research/evaluation rules remain unchanged. Release packaging is transport-only and cannot be used as justification for model or feature changes.
