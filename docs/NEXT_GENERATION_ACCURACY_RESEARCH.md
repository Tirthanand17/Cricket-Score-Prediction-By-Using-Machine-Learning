# Next-generation accuracy research

This phase improves **cricket innings score prediction** for college and academic research while preserving the integrity of the already-published T20, ODI, and Test results.

## Why a new research generation is required

The previous final holdouts have already been consumed. Their scores are known and therefore they are no longer valid unseen evidence for choosing features, models, hyperparameters, ensemble weights, calibration, or stopping rules.

The immutable cutoffs are recorded in `config/next_generation_accuracy_lock.json` and verified against the original T20, ODI, and Test evidence files.

| Format | Historical development may use | Consumed final holdout | Fresh data eligible after |
| --- | --- | --- | --- |
| T20 | through 2025-08-02 | 2025-08-03 through 2026-09-09 | 2026-09-09 |
| ODI | through 2024-12-08 | 2024-12-10 through 2026-09-09 | 2026-09-09 |
| Test | through 2024-08-15 | 2024-08-21 through 2026-08-27 | 2026-08-30 |

The Test fresh-data boundary is after the latest match end date in the locked historical source, not merely after the final-holdout start-date boundary.

## Development protocol

Candidate research is performed only on each format's historical development period. Model comparison must use expanding chronological walk-forward validation with whole matches and same-date grouping. Later validation windows are never allowed to leak into earlier training history.

The shared implementation is `src/cricket_predictor/modeling/walk_forward.py`. It provides:

- a hard consumed-holdout date guard;
- an explicit historical-development filter;
- deterministic expanding walk-forward folds;
- candidate ranking by mean primary error, worst-fold primary error, then mean secondary error.

The purpose of the worst-fold tie-break is to avoid choosing a model that has a good average only because one period performs unusually well while another period degrades badly.

## Accuracy work allowed in this phase

The next-generation research track may compare leakage-safe feature sets, point-model families, recency weighting, and stage/checkpoint-aware ensembles. Any new historical feature must be computable using information available **strictly before the match date**. Same-day and future history remain prohibited.

Metrics remain format-aware. T20 research focuses on walk-forward point MAE/RMSE and stage/checkpoint behavior. ODI prioritizes checkpoint-aware MAE before overall error. Test prioritizes macro checkpoint MAE/RMSE because the innings length is not fixed.

No generic percentage-accuracy claim is permitted. A score forecast is a continuous regression problem, so MAE, RMSE, checkpoint metrics, within-run bands, and calibrated interval coverage are the appropriate evidence.

## Fresh future evidence

Matches after the locked historical source are **not automatically a final holdout**. Before any fresh final evidence is opened, a separate future-only split/preregistration must be committed that defines whole-match chronological development/calibration/final windows without looking at the final labels.

A challenger can replace a frozen production model only after all of the following are true:

1. the challenger design is frozen using development evidence only;
2. a new future-only final holdout is preregistered before its labels are inspected;
3. the final evaluation is run once under that preregistration;
4. the result demonstrates the required improvement and calibration behavior;
5. production integration is performed as a separate governed phase.

Until then, the published `production-artifacts-2026-09-14-v1` release and all current runtime models remain unchanged.

## Verification

Run:

```bash
python scripts/verify_next_generation_accuracy_lock.py
pytest -q tests/unit/test_walk_forward.py tests/unit/test_next_generation_accuracy_lock.py
```

The normal repository CI also runs these tests once this work is proposed to `main`.
