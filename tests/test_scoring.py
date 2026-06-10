"""Tests for the risk-tier mapping."""
import pytest

from risk_assessment.scoring import recommend_actions


@pytest.mark.parametrize(
    "score,expected_level",
    [
        (0.95, "HIGH"),
        (0.80, "HIGH"),   # boundary is inclusive
        (0.79, "MEDIUM"),
        (0.50, "MEDIUM"),  # boundary is inclusive
        (0.49, "LOW"),
        (0.00, "LOW"),
    ],
)
def test_tier_thresholds(score, expected_level):
    level, actions = recommend_actions(score)
    assert level == expected_level
    assert isinstance(actions, list) and actions


def test_actions_list_is_a_copy():
    # Callers must not be able to mutate the shared RISK_TIERS definition.
    _, actions = recommend_actions(0.9)
    actions.append("tampered")
    _, actions_again = recommend_actions(0.9)
    assert "tampered" not in actions_again
