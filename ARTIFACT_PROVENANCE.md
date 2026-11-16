# Final artifact provenance

This release contains agent version `2.0.0`. All runtime Python files are copied
without edits and verified against the Final container. Checksums are in
`release/source-sha256.json` and image identity is in `release/image.json`.

## Bundled artifacts

- `t4agent/*.py`: code, prompts, retrieval, aggregation, validation, deadlines.
- `t4agent/fitted.py`: four interval multipliers and one shrinkage multiplier.
- BM25 statistics: built at runtime from the supplied corpus.

No neural weights, stored answers, training corpus, or outcome lookup table
are included. The agent reads the supplied task/corpus and calls the model API.

## Fixed numerical artifact

The contemporaneous participant provenance record identifies calibration labels
published in 2022–2023, no later than **2023-12-31**. Constants were chosen by
re-scoring saved pre-calibration answers with the official scorer, inspecting
grids, and selecting conservative values within a flat region of the score curve.

| Constant | Value | Calibration units identified in the original record |
| --- | ---: | --- |
| `INTERVAL_WIDEN["rate_curve_cross_section"]` | 2.0 | 15 `t4-bt-fomc-curve-*` units |
| `INTERVAL_WIDEN["post_earnings_reaction"]` | 2.0 | 10 `t4-bt-postearn-*` units |
| `INTERVAL_WIDEN["eps_growth_regression"]` | 2.0 | 5 `t4-bt-epsgrowth-*` units |
| `INTERVAL_WIDEN["macro_revision_direction"]` | 0.7 | 12 `t4-bt-macrorev-*` units |
| `POINT_SHRINK["auction_demand"]` | 0.5 | 24 `t4-bt-auction-*` units |

Other families use 1.0. Shrinkage applies only to regression and only when the
model's carry-forward is within four effective standard deviations of its
forecast. The computation is in `t4agent/__main__.py`.

The historical grid's shrinkage diagnostic used the backtest naive forecast;
the submitted runtime uses the model's own carry-forward estimate. The
distributed constants and runtime computation are authoritative for this release.

Historical working-tree identifiers were `runs/v1-cal` and
`backtest/bt/whatif.py`. References in the frozen runtime docstring describe
historical fitting; these are not imports or runtime dependencies. This release
distributes the fitted artifact, not the historical research workspace or a
claim that the fitting experiment has been independently reproduced.

## Historical data disclosure

The original participant record lists public practice units for format handling
and design, and a 2022–2023 calibration split built from FRED/ALFRED, Treasury
Fiscal Data, CFTC, SEC EDGAR/XBRL, and historical Yahoo prices. It also states
that a separate 2025–2026 split was used only for label-free robustness checks
before the Final, and that its labels did not select shipped constants.

These are historical provenance disclosures, not guarantees about undisclosed
Final task cutoffs. No raw backtest data is redistributed. Inference requires
only the fixed constants and legally obtained task/corpus inputs; it does not
contact any of those data providers.

## Model and build

The descriptor discloses `nvidia/nemotron-3-super-120b-a12b`, revision and version
`rl-030326-fp8`, training cutoff `unpublished`, API access. The runtime reads the
actual alias from `MODEL_NAME`.

The submitted OCI index includes BuildKit SLSA v1 provenance. Its resolved
dependency identifies the Python base pinned in this Dockerfile. The original
Dockerfile used `python:3.13-slim`; replacing that floating tag with the resolved
digest is the only build-instruction change. No runtime source was changed.
