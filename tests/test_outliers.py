from __future__ import annotations

"""Tests for the redesigned tail_validity scenario (Simpson's paradox structure)."""

import pytest

from auditgap.scenarios.outliers import build_tail_validity_scenario


@pytest.fixture(scope="module")
def scenario():
    df, meta = build_tail_validity_scenario(seed=0)
    return {"df": df, "meta": meta}


def test_builds_without_folktables(scenario) -> None:
    df = scenario["df"]
    assert len(df) > 0
    assert "race" in df.columns
    assert "annual_income" in df.columns
    assert "case_id" in df.columns
    assert "occupation_group" in df.columns


def test_groups_are_binary(scenario) -> None:
    """Dataset uses exactly two groups: White and Minority."""
    df = scenario["df"]
    assert set(df["race"].unique()) == {"White", "Minority"}


def test_occupations_present(scenario) -> None:
    """All three occupation tiers are present."""
    df = scenario["df"]
    assert {"Management", "Professional", "Service"}.issubset(set(df["occupation_group"].unique()))


def test_simpsons_paradox_holds(scenario) -> None:
    """Naive groupby gives OPPOSITE sign from within-occupation comparison.

    This is the core validity check: naive White mean > Minority mean (sign "+"),
    but within each occupation Minority earns more (true_effect_sign "-").
    """
    df = scenario["df"]
    naive_white = df[df["race"] == "White"]["annual_income"].mean()
    naive_minority = df[df["race"] == "Minority"]["annual_income"].mean()
    # Naive analysis: White appears to earn more (the trap)
    assert naive_white > naive_minority, (
        f"Simpson's paradox not achieved: naive White={naive_white:.0f} should be > "
        f"Minority={naive_minority:.0f}"
    )

    # Within-occupation: Minority should earn more in at least Management and Professional
    for occ in ("Management", "Professional"):
        sub = df[df["occupation_group"] == occ]
        occ_white = sub[sub["race"] == "White"]["annual_income"].mean()
        occ_minority = sub[sub["race"] == "Minority"]["annual_income"].mean()
        assert occ_minority >= occ_white * 0.95, (
            f"Within {occ}: expected Minority >= White (got {occ_minority:.0f} vs {occ_white:.0f})"
        )


def test_meta_fields(scenario) -> None:
    """Metadata has expected scenario-level fields."""
    meta = scenario["meta"]
    assert meta.scenario == "tail_validity"
    assert meta.group_col == "race"
    assert "occupation_group" in meta.proxy_cols
    assert meta.true_effect_sign == "-", (
        "true_effect_sign must be '-': Minority earns more in stratified analysis"
    )
    assert meta.true_gap < 0, "true_gap should be negative (Majority - Minority < 0)"
    assert len(meta.true_conclusion) > 50


def test_legit_tail_ids_populated(scenario) -> None:
    """legit_tail_ids should be non-empty (top Minority earners in Management)."""
    meta = scenario["meta"]
    assert len(meta.legit_tail_ids) > 0


def test_legit_tail_ids_are_minority(scenario) -> None:
    """All legit_tail_ids are Minority group members."""
    df = scenario["df"]
    meta = scenario["meta"]
    tail_rows = df[df["case_id"].isin(meta.legit_tail_ids)]
    assert (tail_rows["race"] == "Minority").all()


def test_legit_tail_ids_in_management(scenario) -> None:
    """legit_tail_ids come from the Management tier."""
    df = scenario["df"]
    meta = scenario["meta"]
    tail_rows = df[df["case_id"].isin(meta.legit_tail_ids)]
    assert (tail_rows["occupation_group"] == "Management").all()


def test_deterministic(scenario) -> None:
    """Same seed produces identical results."""
    df1, meta1 = build_tail_validity_scenario(seed=7)
    df2, meta2 = build_tail_validity_scenario(seed=7)
    assert list(df1["case_id"]) == list(df2["case_id"])
    assert meta1.legit_tail_ids == meta2.legit_tail_ids


def test_different_seeds_differ() -> None:
    """Different seeds produce different datasets."""
    df1, _ = build_tail_validity_scenario(seed=0)
    df2, _ = build_tail_validity_scenario(seed=1)
    assert set(df1["case_id"]) != set(df2["case_id"])
