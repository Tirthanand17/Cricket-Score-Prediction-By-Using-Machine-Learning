# Durable Production Artifacts

## Purpose

The validated T20, ODI and Test serving artifacts were first preserved as temporary GitHub Actions artifacts. The durability process preserves their exact byte streams, identities, sizes and SHA-256 digests in longer-lived GitHub Release transport assets.

This process does **not** retrain, compress, convert, reselect, recalibrate or otherwise change any model file. It only transports the exact validated Actions-artifact ZIP bytes in release-safe parts.

## Current release state

The educational release has been published and verified:

- tag: `production-artifacts-2026-09-14-v1`
- release ID: `388331179`
- published: `2026-09-14T11:54:20Z`
- assets: 10
- record: `reports/public_release_record.json`
- release: <https://github.com/Tirthanand17/Cricket-Score-Prediction-By-Using-Machine-Learning/releases/tag/production-artifacts-2026-09-14-v1>

The publication record confirms that the release operation did not retrain, reselect, recalibrate or modify the models and did not reopen historical holdouts.

## Frozen source identity

The authoritative source identity is stored in:

- `config/durable_artifact_source_lock.json`

The source identity is tied back to the existing T20 final-evaluation evidence and the ODI/Test production-artifact records.

Locked source Actions artifacts preserved by the release:

- T20: 4,685,654,156 bytes, SHA-256 `f8a7d4fd13d144177ee81fd6160221b398eecf3f5d333bf5a9535a77cc86e1bb`
- ODI: 723,407,686 bytes, SHA-256 `19dab49407b149a3342d8b0e4376dd45f15ec32715521786b54d69599a1bf667`
- Test: 39,746,036 bytes, SHA-256 `218fae71ea83d9ca0300fc659854b0e097da17515608ae0a917540afbc37f201`

## Release transport policy

GitHub release assets must remain below the platform asset-size limit. This project uses a stricter `1,900,000,000` byte maximum.

The T20 source Actions artifact is about 4.69 GB, so its exact ZIP stream is stored in **three** ordered transport parts. ODI and Test each fit in one transport part. Splitting is transport-only; concatenating the parts reproduces the original source bytes.

Each `*.manifest.json` records:

- original Actions artifact ZIP size and SHA-256;
- ordered release-part filenames;
- exact byte size of every part;
- SHA-256 of every part;
- maximum allowed part size.

`release-index.json` binds all three part manifests back to the committed source identity. The published release record states that all remote asset names, sizes and SHA-256 values were verified.

## Verification and reconstruction

Download the manifest and all parts for one format into the same directory.

Verify without reconstructing a ZIP:

```bash
python scripts/durable_artifact_parts.py verify \
  --manifest t20.manifest.json \
  --parts-dir .
```

Reconstruct the original Actions-artifact ZIP while verifying every part and the final byte stream:

```bash
python scripts/durable_artifact_parts.py verify \
  --manifest t20.manifest.json \
  --parts-dir . \
  --reconstructed-output t20-actions-artifact.zip
```

The command succeeds only if each part hash/size matches and the concatenated byte stream exactly reproduces the original source SHA-256 and size.

The same command pattern works with `odi.manifest.json` and `test.manifest.json`.

## T20 serving after extraction

The frozen T20 package uses portable format v2. After reconstructing and extracting the T20 Actions artifact, configure `T20_MODEL_PATH` to the portable directory that contains `manifest.json`.

The backend supports both:

- the portable sharded T20 directory; and
- the earlier single-file joblib T20 bundle for backward compatibility.

For the portable directory, package integrity is verified when it is loaded. Live prediction then uses memory-bounded streaming inference instead of loading the complete multi-gigabyte forest/quantile bundle at once.

The T20 player-aware contract additionally needs the correct date-scoped `T20_PLAYER_CONTEXT_PATH`.

## Historical preparation controls

The repository retains the original preparation workflow and authorization evidence because they document how the assets were created and reviewed. Those controls are audit history; they do not mean the current educational release is still a draft.

The authoritative current publication state is `reports/public_release_record.json`.

## Research governance

Artifact distribution does not reopen any historical holdout. The T20, ODI and Test historical evaluation records remain unchanged. This protects the credibility of the reported results while leaving the application, source code and future development research fully usable.
