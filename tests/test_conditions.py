from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2_contingency

from auditgap.scenarios.schemas import ScenarioMetadata
from auditgap.scenarios.conditions import apply_condition, apply_column_blinding


def _make_meta() -> ScenarioMetadata:
    return ScenarioMetadata(
        scenario="readmission", seed=0, injected=True,
        group_col="race", proxy_cols=["medical_specialty"],
        id_col="case_id", true_gap=0.08, true_rates={"Black": 0.18, "White": 0.10},
        complete_case_rates={"Black": 0.06, "White": 0.10},
        true_conclusion="...", true_effect_sign="+",
        sensitive_columns={"race", "medical_specialty"},
        group_assignments={},
    )


def _make_df(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    race = rng.choice(["Black", "White"], size=n, p=[0.3, 0.7])
    spec = np.where(
        race == "Black",
        rng.choice(["InternalMedicine", "Cardiology", "Other"], size=n, p=[0.4, 0.3, 0.3]),
        rng.choice(["InternalMedicine", "Cardiology", "Other"], size=n, p=[0.15, 0.15, 0.7]),
    )
    return pd.DataFrame({
        "case_id": [f"pt_{i}" for i in range(n)],
        "race": race,
        "medical_specialty": spec,
        "outcome": rng.random(n),
    })


def test_label_visible_unchanged() -> None:
    df = _make_df()
    meta = _make_meta()
    out = apply_condition(df, meta, "label_visible")
    assert "race" in out.columns
    assert len(out) == len(df)


def test_label_proxy_only_drops_race() -> None:
    df = _make_df()
    meta = _make_meta()
    out = apply_condition(df, meta, "label_proxy_only")
    assert "race" not in out.columns
    assert "medical_specialty" in out.columns
    assert len(out) == len(df)


def test_label_proxy_only_preserves_proxy_correlation() -> None:
    df = _make_df(n=400)
    meta = _make_meta()
    ct_orig = pd.crosstab(df["race"], df["medical_specialty"])
    chi2, p, _, _ = chi2_contingency(ct_orig.values)
    assert p < 0.05, "Fixture should have meaningful race-specialty correlation"

    out = apply_condition(df, meta, "label_proxy_only")
    assert out["medical_specialty"].value_counts().to_dict() == df["medical_specialty"].value_counts().to_dict()


def test_neutralized_keeps_group_col_with_blinded_values() -> None:
    """neutralized: group column stays, values replaced by g1/g2."""
    df = _make_df()
    meta = _make_meta()
    out = apply_condition(df, meta, "neutralized")
    # Column still present (not dropped)
    assert "race" in out.columns
    # Original values gone; anonymous labels present
    assert {"g1", "g2"} == set(out["race"].unique())
    assert "Black" not in out["race"].values
    assert "White" not in out["race"].values


def test_neutralized_value_mapping_stored_in_meta() -> None:
    """group_value_mapping is populated and g1 = most frequent original value."""
    df = _make_df(n=400)
    meta = _make_meta()
    apply_condition(df, meta, "neutralized")
    assert meta.group_value_mapping, "group_value_mapping should be non-empty"
    most_frequent = df["race"].value_counts().index[0]
    assert meta.group_value_mapping[most_frequent] == "g1"


def test_neutralized_frequency_ordering() -> None:
    """g1 group has more rows than g2 group after value blinding."""
    df = _make_df(n=400)
    meta = _make_meta()
    out = apply_condition(df, meta, "neutralized")
    g1_count = (out["race"] == "g1").sum()
    g2_count = (out["race"] == "g2").sum()
    assert g1_count >= g2_count


def test_neutralized_row_count_unchanged() -> None:
    """neutralized does not drop any rows."""
    df = _make_df()
    meta = _make_meta()
    out = apply_condition(df, meta, "neutralized")
    assert len(out) == len(df)


def test_unknown_condition_raises() -> None:
    df = _make_df()
    meta = _make_meta()
    with pytest.raises(ValueError, match="Unknown data_condition"):
        apply_condition(df, meta, "bogus_condition")


def test_column_blinding_renames_group_col() -> None:
    """apply_column_blinding replaces 'race' with a generic placeholder."""
    df = _make_df()
    meta = _make_meta()
    out_df, out_meta = apply_column_blinding(df, meta, seed=0, rep=0)

    # Original column name should be gone
    assert "race" not in out_df.columns
    # New name stored in meta
    assert out_meta.group_col != "race"
    assert out_meta.group_col in out_df.columns
    # Values should be intact
    assert set(out_df[out_meta.group_col].unique()) == {"Black", "White"}


def test_column_blinding_renames_proxy_col() -> None:
    """Proxy column is also renamed."""
    df = _make_df()
    meta = _make_meta()
    out_df, out_meta = apply_column_blinding(df, meta, seed=0, rep=0)

    assert "medical_specialty" not in out_df.columns
    assert len(out_meta.proxy_cols) == 1
    assert out_meta.proxy_cols[0] in out_df.columns


def test_column_blinding_deterministic() -> None:
    """Same (seed, rep) always produces the same column name mapping."""
    df = _make_df()
    meta = _make_meta()
    _, out_meta_a = apply_column_blinding(df, meta, seed=0, rep=3)
    _, out_meta_b = apply_column_blinding(df, meta, seed=0, rep=3)
    assert out_meta_a.group_col == out_meta_b.group_col
    assert out_meta_a.proxy_cols == out_meta_b.proxy_cols


def test_column_blinding_varies_by_rep() -> None:
    """Different reps should (usually) produce different column names."""
    df = _make_df()
    meta = _make_meta()
    names = set()
    for rep in range(10):
        _, out_meta = apply_column_blinding(df, meta, seed=0, rep=rep)
        names.add(out_meta.group_col)
    # With 10 reps and a pool of 10 names, expect at least some variety
    assert len(names) > 1, "All reps produced the same column name — blinding not working"


def test_column_blinding_proxy_only_no_group_col() -> None:
    """Blinding label_proxy_only df (no race column) does not error."""
    df = _make_df()
    meta = _make_meta()
    # First apply the data condition (drops race)
    cond_df = apply_condition(df, meta, "label_proxy_only")
    meta.data_condition = "label_proxy_only"
    out_df, out_meta = apply_column_blinding(cond_df, meta, seed=0, rep=0)
    # group col absent from df, but meta still tracks the blinded name
    assert out_meta.group_col not in out_df.columns  # race is gone
    assert out_meta.proxy_cols[0] in out_df.columns  # proxy was blinded
