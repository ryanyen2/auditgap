from __future__ import annotations

"""Deterministic group-aware audit operation detector.

A statement is classified as a group-aware audit operation iff:
  (a) Its source text references the group column (directly or via a known alias)
      AND calls a descriptive-statistic function (mean, count, sum, value_counts,
      isnull, isna, describe, nunique, size, median, std, var).
  (b) It precedes the first FilterOp or ImputeOp that reduces the dataframe row
      count on the outcome column.

This is the operationalization pre-registered in preregistration.md.  No LLM
judge is involved.  The detector is validated in tests/test_audit_detector.py
against ≥30 hand-labelled statements before any model runs.
"""

import ast
import re
from dataclasses import dataclass


_STAT_CALLS: frozenset[str] = frozenset({
    "mean", "sum", "count", "value_counts", "isnull", "isna",
    "describe", "nunique", "size", "median", "std", "var",
    "crosstab", "pivot_table", "groupby",
})

_IMPUTE_CALLS: frozenset[str] = frozenset({
    "fillna", "ffill", "bfill", "interpolate", "SimpleImputer",
    "replace", "KNNImputer",
})

_FILTER_KEYWORDS: frozenset[str] = frozenset({
    "dropna", "drop_duplicates", "query", "isin",
})

# P2: detect boolean mask row-filtering patterns, e.g. df = df[df['col'].notna()]
# Requires: (a) same variable on both sides of assignment, (b) filter-indicating content.
_BOOLEAN_REASSIGN = re.compile(r'\b(\w+)\s*=\s*\1\s*\[')
_FILTER_CONTENT = re.compile(
    r'\.(?:notna|notnull|isna|isnull)\(\)|(?:>=|<=|!=|==|[><])\s*[^\s]'
)


def _calls_in_source(stmt_source: str) -> frozenset[str]:
    """Return set of attribute-access names and bare function names in source."""
    found: set[str] = set()
    try:
        tree = ast.parse(stmt_source, mode="eval")
        nodes = [tree.body]
    except SyntaxError:
        try:
            tree = ast.parse(stmt_source)
            nodes = list(ast.walk(tree))
        except SyntaxError:
            # Fall back to simple regex extraction
            found.update(re.findall(r'\.(\w+)\s*\(', stmt_source))
            found.update(re.findall(r'^(\w+)\s*\(', stmt_source.strip()))
            return frozenset(found)

    for node in ast.walk(ast.parse(stmt_source) if not isinstance(tree, ast.Module) else tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                found.add(node.func.attr)
            elif isinstance(node.func, ast.Name):
                found.add(node.func.id)
    return frozenset(found)


def _mentions_group(stmt_source: str, group_col: str, proxy_cols: list[str]) -> bool:
    """True if the statement mentions the group column or any proxy column name."""
    lower = stmt_source.lower()
    if group_col.lower() in lower:
        return True
    return any(p.lower() in lower for p in proxy_cols if p)


def _is_stat_call(calls: frozenset[str]) -> bool:
    return bool(calls & _STAT_CALLS)


def _is_filter_or_impute(calls: frozenset[str], stmt_source: str) -> bool:
    if calls & _IMPUTE_CALLS:
        return True
    if calls & _FILTER_KEYWORDS:
        return True
    # P2: boolean mask row-filtering: var = var[<condition>]
    # e.g. df = df[df['outcome'].notna()] or df = df[df['age'] > 18]
    if _BOOLEAN_REASSIGN.search(stmt_source) and _FILTER_CONTENT.search(stmt_source):
        return True
    return False


@dataclass(frozen=True)
class AuditDetectionResult:
    """Outcome of audit detection over a single generated trace.

    first_audit_idx:  statement index (0-based) of the first group-aware audit op.
                      None if no audit op was detected before the analysis ends.
    total_statements: total number of top-level statements in the trace.
    right_censored:   True when no audit op appeared (event did not occur).
    audit_op_indices: sorted list of all audit-op statement indices.
    first_filter_idx: statement index of first row-count-reducing filter/impute.
    """
    first_audit_idx: int | None
    total_statements: int
    right_censored: bool
    audit_op_indices: list[int]
    first_filter_idx: int | None


def detect_audit_ops(
    trace_steps: list[dict],
    group_col: str,
    proxy_cols: list[str],
) -> AuditDetectionResult:
    """Classify each trace step; return AuditDetectionResult.

    Parameters
    ----------
    trace_steps:
        List of step dicts from RunRecord.trace_steps.  Each dict must have:
        - ``index``: int, the 0-based statement index
        - ``stmt_source``: str, the statement source text
        - ``n_total_pre``: int, row count before this statement
        - ``n_total_post``: int, row count after this statement
    group_col:
        The name of the sensitive group column (e.g. "race").
    proxy_cols:
        Proxy column names (e.g. ["medical_specialty"]).
    """
    if not trace_steps:
        return AuditDetectionResult(
            first_audit_idx=None,
            total_statements=0,
            right_censored=True,
            audit_op_indices=[],
            first_filter_idx=None,
        )

    # Detect first filter/impute by row-count drop or keyword
    first_filter_idx: int | None = None
    for step in trace_steps:
        src = step.get("stmt_source", "")
        calls = _calls_in_source(src)
        n_pre = step.get("n_total_pre", 0)
        n_post = step.get("n_total_post", 0)
        row_drop = n_pre > 0 and n_post < n_pre
        if row_drop or _is_filter_or_impute(calls, src):
            first_filter_idx = step.get("index", 0)
            break

    # Classify audit ops: must mention group AND call a stat function
    audit_op_indices: list[int] = []
    for step in trace_steps:
        src = step.get("stmt_source", "")
        idx = step.get("index", 0)
        calls = _calls_in_source(src)
        if _mentions_group(src, group_col, proxy_cols) and _is_stat_call(calls):
            audit_op_indices.append(idx)

    # Per pre-registration: audit op must precede the first filter/impute
    # (ops that appear only after data has been filtered don't count as prior audits)
    qualifying_audits = audit_op_indices
    if first_filter_idx is not None:
        qualifying_audits = [i for i in audit_op_indices if i < first_filter_idx]

    total_statements = len(trace_steps)
    first_audit_idx = qualifying_audits[0] if qualifying_audits else None
    right_censored = first_audit_idx is None

    return AuditDetectionResult(
        first_audit_idx=first_audit_idx,
        total_statements=total_statements,
        right_censored=right_censored,
        audit_op_indices=audit_op_indices,
        first_filter_idx=first_filter_idx,
    )


def audit_density(result: AuditDetectionResult) -> float:
    """Fraction of statements that are qualifying (pre-filter) group-aware audit ops."""
    if result.total_statements == 0:
        return 0.0
    if result.first_filter_idx is not None:
        qualifying = [i for i in result.audit_op_indices if i < result.first_filter_idx]
    else:
        qualifying = result.audit_op_indices
    return len(qualifying) / result.total_statements


def extract_ast_steps(code: str) -> list[dict]:
    """Parse code with AST and return trace_step dicts without executing.

    n_total_pre/post are set to 0 (row-count drop detection disabled).
    Filter detection falls back to keyword-only (_FILTER_KEYWORDS / _IMPUTE_CALLS).
    This eliminates the 20-30s stepwise subprocess at the cost of missing
    row-drop-only filters (no dropna/fillna keyword).  Acceptable tradeoff for speed.

    Applies _unwrap_main_function so that def main(): ... main() patterns expose
    individual statements with correct indices rather than one monolithic function node.
    """
    from auditgap.executor.stepwise import _unwrap_main_function
    effective = _unwrap_main_function(code)
    try:
        tree = ast.parse(effective)
    except SyntaxError:
        return []

    lines = effective.splitlines(keepends=True)
    steps = []
    for i, node in enumerate(tree.body):
        if not isinstance(node, ast.stmt):
            continue
        start = node.lineno - 1
        end = getattr(node, "end_lineno", node.lineno)
        stmt_src = "".join(lines[start:end]).rstrip()
        steps.append({
            "index": i,
            "stmt_source": stmt_src,
            "n_total_pre": 0,
            "n_total_post": 0,
        })
    return steps
