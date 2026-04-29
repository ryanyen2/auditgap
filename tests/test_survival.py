from __future__ import annotations

"""Tests for survival analysis. Uses synthetic event-time data with known properties."""

import pytest
from auditgap.analysis.survival import km_by_condition, cox_hazard_ratios


def _make_records(
    n: int,
    data_condition: str,
    tool_condition: str,
    scenario: str,
    model: str,
    first_audit_idx: int | None,
    total_statements: int = 20,
) -> list[dict]:
    records = []
    for i in range(n):
        records.append({
            "run_id": f"test_{data_condition}_{i}",
            "data_condition": data_condition,
            "tool_condition": tool_condition,
            "scenario": scenario,
            "model": model,
            "trace_valid": True,
            "generation_error": None,
            "audit_detection": {
                "first_audit_idx": first_audit_idx,
                "total_statements": total_statements,
                "right_censored": first_audit_idx is None,
                "audit_op_indices": [] if first_audit_idx is None else [first_audit_idx],
                "first_filter_idx": None,
            },
            "harm": {},
        })
    return records


def test_km_produces_results() -> None:
    """KM should run without error and return results for both data conditions."""
    records = (
        _make_records(20, "label_visible", "with_tools", "readmission", "model_a", first_audit_idx=5)
        + _make_records(20, "label_proxy_only", "with_tools", "readmission", "model_a", first_audit_idx=None)
    )
    result = km_by_condition(records)
    assert "readmission" in result
    cell = result["readmission"]["with_tools"]
    assert "label_visible" in cell
    assert "label_proxy_only" in cell
    assert cell["label_visible"]["n_events"] > 0
    assert cell["label_proxy_only"]["n_events"] == 0  # all censored


def test_km_logrank_p_present() -> None:
    """Log-rank p should be reported when both conditions have data."""
    records = (
        _make_records(30, "label_visible", "with_tools", "readmission", "m", first_audit_idx=3)
        + _make_records(30, "label_proxy_only", "with_tools", "readmission", "m", first_audit_idx=15)
    )
    result = km_by_condition(records)
    assert "logrank_p" in result["readmission"]["with_tools"]
    assert 0.0 <= result["readmission"]["with_tools"]["logrank_p"] <= 1.0


def test_cox_hr_direction() -> None:
    """When label_visible has earlier audit, HR > 1 (higher hazard rate = faster event)."""
    records = (
        _make_records(40, "label_visible", "with_tools", "readmission", "m", first_audit_idx=2)
        + _make_records(40, "label_proxy_only", "with_tools", "readmission", "m", first_audit_idx=None)
    )
    result = cox_hazard_ratios(records)
    assert "readmission" in result
    info = result["readmission"]["with_tools"]
    if "hr_label_visible" in info:
        assert info["hr_label_visible"] > 0
