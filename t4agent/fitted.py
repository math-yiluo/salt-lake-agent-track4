"""Per-family constants fitted on the backtest's calibration split (labels published on or before
2023-12-31), by re-scoring v1's saved answers with the official scorer (``backtest/bt/whatif.py``).
Values and the units they come from are listed in ``ARTIFACT_PROVENANCE.md``. Each was chosen inside
the flat part of its curve and pulled toward 1.0 (or toward the wide side), not at the best point.
Families not listed keep 1.0.
"""
from __future__ import annotations

# interval half-widths scaled around the point
INTERVAL_WIDEN: dict[str, float] = {
    "rate_curve_cross_section": 2.0,
    "post_earnings_reaction": 2.0,
    "eps_growth_regression": 2.0,
    "macro_revision_direction": 0.7,
}

# regression points pulled toward the model's own carry-forward value: p' = cf + lam (p - cf)
POINT_SHRINK: dict[str, float] = {
    "auction_demand": 0.5,
}
