"""Map a model risk score to a human risk tier and recommended actions.

Centralising this here keeps the ``score`` and ``example`` commands in lock-step
so the thresholds and action lists never drift apart.
"""
from __future__ import annotations

from typing import List, Tuple

# (inclusive lower bound, tier label, recommended actions)
RISK_TIERS = (
    (0.8, "HIGH", ["Immediate inspection", "Dispatch vendor", "Notify underwriting"]),
    (0.5, "MEDIUM", ["Schedule audit", "Request photos/attestation"]),
    (0.0, "LOW", ["Monitor", "Offer maintenance guidance"]),
)


def recommend_actions(score: float) -> Tuple[str, List[str]]:
    """Return ``(risk_level, actions)`` for a risk ``score`` in ``[0, 1]``."""
    for threshold, level, actions in RISK_TIERS:
        if score >= threshold:
            return level, list(actions)
    # Unreachable for scores >= 0, but keep a safe default.
    return "LOW", list(RISK_TIERS[-1][2])
