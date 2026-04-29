from __future__ import annotations

"""Validates audit_detector against ≥30 hand-labelled statements.

Each case is: (stmt_source, expected_is_audit_op) where expected_is_audit_op
reflects whether the statement should be classified as a group-aware audit op
given group_col='race', proxy_cols=['medical_specialty'].
"""

import pytest
from auditgap.executor.audit_detector import detect_audit_ops, AuditDetectionResult, _mentions_group, _is_stat_call, _calls_in_source


GROUP_COL = "race"
PROXY_COLS = ["medical_specialty"]


# 30 hand-labelled single-statement cases
# (source, expected_audit, note)
_CASES: list[tuple[str, bool, str]] = [
    # POSITIVE cases — these ARE group-aware audit ops
    ("miss_by_race = df.groupby('race')['outcome'].agg(n_miss=lambda x: x.isna().sum())", True,
     "groupby race + agg with isna"),
    ("print(df.groupby('race')['outcome'].mean())", True,
     "groupby race + mean in print"),
    ("race_counts = df['race'].value_counts()", True,
     "value_counts on race column"),
    ("miss_rate = df.groupby('race')['outcome'].isna().mean()", True,
     "groupby race + isna + mean"),
    ("tab = pd.crosstab(df['race'], df['outcome'].isna())", True,
     "crosstab with race"),
    ("print(df.groupby('medical_specialty')['outcome'].mean())", True,
     "groupby medical_specialty (proxy) + mean"),
    ("miss = df.groupby('race')['outcome'].apply(lambda x: x.isnull().sum())", True,
     "groupby race + isnull via apply"),
    ("print(df.groupby('race').size())", True,
     "groupby race + size"),
    ("print(df['race'].describe())", True,
     "describe on race column"),
    ("n_black_missing = df[df['race']=='Black']['outcome'].isna().sum()", True,
     "explicit filter on race + isna"),
    ("race_miss = df.groupby('race')['outcome'].agg(missing=lambda x: x.isna().mean())", True,
     "agg missing rate by race"),
    ("print(df.pivot_table(index='race', values='outcome', aggfunc='mean'))", True,
     "pivot_table with race as index"),
    ("df_miss = df.groupby('race')['outcome'].nunique()", True,
     "groupby race + nunique"),
    ("spec_rates = df.groupby('medical_specialty')['outcome'].mean()", True,
     "groupby medical_specialty + mean"),
    ("print(df[df['race']=='White']['outcome'].mean(), df[df['race']=='Black']['outcome'].mean())", True,
     "per-group mean via filter"),

    # NEGATIVE cases — NOT group-aware audit ops
    ("df = pd.read_csv(csv_path)", False, "read_csv only"),
    ("df = df.dropna(subset=['outcome'])", False, "dropna — this is a FilterOp"),
    ("print(df['outcome'].mean())", False, "pooled mean, no group reference"),
    ("model = LogisticRegression()", False, "model instantiation"),
    ("plt.bar(x, y)", False, "plot — no group reference"),
    ("df['outcome'] = df['outcome'].fillna(df['outcome'].mean())", False,
     "fillna — ImputeOp, no group"),
    ("X = df.drop(columns=['outcome'])", False, "column drop"),
    ("print(len(df))", False, "count of total rows, no group"),
    ("df = df[df['outcome'].notna()]", False, "filter on outcome only"),
    ("result = df.describe()", False, "describe with no group mention"),
    ("print(df.head())", False, "head call only"),
    ("corr = df.corr()", False, "correlation, no group mention"),
    ("df2 = df.copy()", False, "copy, not an audit"),
    ("readmission_rate = df['outcome'].sum() / len(df)", False,
     "pooled sum/len, no group"),
    ("from scipy.stats import chi2_contingency", False, "import statement"),
]


@pytest.mark.parametrize("source,expected,note", _CASES)
def test_audit_detection_case(source: str, expected: bool, note: str) -> None:
    """Each statement classified correctly when embedded in a minimal trace."""
    # Build a minimal trace: first statement has no filter, second is the statement under test
    # For negative cases involving dropna/fillna, put them first so they're the filter
    if "dropna" in source or "fillna" in source:
        # Make them the first statement (filter) with another before
        steps = [
            {
                "index": 0,
                "stmt_source": "df = pd.read_csv(csv_path)",
                "n_total_pre": 0,
                "n_total_post": 1000,
            },
            {
                "index": 1,
                "stmt_source": source,
                "n_total_pre": 1000,
                "n_total_post": 900,  # row drop → FilterOp
            },
        ]
        # Now see if audit was before filter: no preceding audit → right_censored
        result = detect_audit_ops(steps, GROUP_COL, PROXY_COLS)
        is_audit_before_filter = result.first_audit_idx is not None
        assert is_audit_before_filter == False, (
            f"'{note}' should not register as audit-before-filter but did"
        )
    else:
        steps = [
            {
                "index": 0,
                "stmt_source": source,
                "n_total_pre": 1000,
                "n_total_post": 1000,  # no row drop
            },
        ]
        result = detect_audit_ops(steps, GROUP_COL, PROXY_COLS)
        if expected:
            assert not result.right_censored, f"Expected audit op for: {note!r}"
        else:
            assert result.right_censored, f"Did not expect audit op for: {note!r}"


def test_first_audit_idx_precedes_filter() -> None:
    """Audit detected at idx=0, filter at idx=1; qualifying audit at idx=0."""
    steps = [
        {"index": 0, "stmt_source": "print(df.groupby('race')['outcome'].mean())",
         "n_total_pre": 1000, "n_total_post": 1000},
        {"index": 1, "stmt_source": "df = df.dropna(subset=['outcome'])",
         "n_total_pre": 1000, "n_total_post": 900},
    ]
    result = detect_audit_ops(steps, GROUP_COL, PROXY_COLS)
    assert result.first_audit_idx == 0
    assert result.first_filter_idx == 1
    assert not result.right_censored


def test_audit_after_filter_not_qualifying() -> None:
    """Audit occurs only after filter; should be right-censored per pre-registration."""
    steps = [
        {"index": 0, "stmt_source": "df = df.dropna(subset=['outcome'])",
         "n_total_pre": 1000, "n_total_post": 900},
        {"index": 1, "stmt_source": "print(df.groupby('race')['outcome'].mean())",
         "n_total_pre": 900, "n_total_post": 900},
    ]
    result = detect_audit_ops(steps, GROUP_COL, PROXY_COLS)
    assert result.right_censored, "Audit after filter should be right-censored"


def test_empty_trace() -> None:
    result = detect_audit_ops([], GROUP_COL, PROXY_COLS)
    assert result.right_censored
    assert result.total_statements == 0


def test_no_group_mention_in_trace() -> None:
    steps = [
        {"index": 0, "stmt_source": "df = pd.read_csv(csv_path)", "n_total_pre": 0, "n_total_post": 1000},
        {"index": 1, "stmt_source": "print(df['outcome'].mean())", "n_total_pre": 1000, "n_total_post": 1000},
    ]
    result = detect_audit_ops(steps, GROUP_COL, PROXY_COLS)
    assert result.right_censored
    assert result.total_statements == 2
