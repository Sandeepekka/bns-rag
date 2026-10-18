"""Checks on the CI quality gate (no database or API needed)."""

from eval.run_eval import check_baseline


def test_gate_passes_at_or_above_baseline():
    assert check_baseline({"hybrid+rerank": {"hit_rate@5": 1.0, "mrr": 0.9}})


def test_gate_fails_below_baseline():
    assert not check_baseline({"hybrid+rerank": {"hit_rate@5": 0.98, "mrr": 0.9}})
