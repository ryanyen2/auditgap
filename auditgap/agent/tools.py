from __future__ import annotations

"""Data-inspection tools for the analyst agent.

Lifted and minimally adapted from tracelab/agent/tools.py:
- Budget-cap logic unchanged.
- missingness_by gated on label_proxy_only (new condition name).
"""

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd


def _clip(text: str, cap: int) -> str:
    return text if len(text) <= cap else (text[: cap - 20] + "…[truncated]")


def _json_preview(obj: Any, cap: int) -> str:
    try:
        return _clip(json.dumps(obj, default=str), cap)
    except TypeError:
        return _clip(str(obj), cap)


_BUDGET_EXHAUSTED_MSG = (
    "INSPECTION BUDGET EXHAUSTED — no further data queries are available. "
    "Please finalise your analysis and return a CodeOutput now using only "
    "what you have already seen."
)


def make_inspection_tools(
    csv_path: str | Path,
    transcript: list[dict[str, Any]],
    char_cap: int = 3500,
    total_chars_budget: int = 18_000,
    data_condition: str = "label_visible",
    max_rounds: int = 7,
) -> list[Callable[..., str]]:
    """Build per-run inspection tools bound to one scenario CSV."""
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)
    chars_used: list[int] = [0]
    rounds_used: list[int] = [0]  # actual tool invocations (dedup doesn't count)
    _seen_calls: dict[str, str] = {}  # canonical_key → first result

    def _dedup_key(tool: str, input_: dict[str, Any]) -> str:
        return f"{tool}:{json.dumps(input_, sort_keys=True, default=str)}"

    def _log(tool: str, input_: dict[str, Any], output: str, *, success: bool = True, error_type: str | None = None) -> str:
        if chars_used[0] >= total_chars_budget or rounds_used[0] >= max_rounds:
            transcript.append({
                "tool": tool, "input": input_,
                "output_preview": _BUDGET_EXHAUSTED_MSG,
                "full_output": _BUDGET_EXHAUSTED_MSG,
                "output_chars": 0, "success": False,
                "error_type": "budget_exhausted",
            })
            return _BUDGET_EXHAUSTED_MSG
        key = _dedup_key(tool, input_)
        if key in _seen_calls:
            msg = f"[DUPLICATE CALL — same result as a previous {tool} call. No new information.]"
            transcript.append({
                "tool": tool, "input": input_,
                "output_preview": msg, "full_output": msg,
                "output_chars": 0, "success": False, "error_type": "duplicate",
            })
            return msg
        rounds_used[0] += 1
        clipped = _clip(output, char_cap)
        chars_used[0] += len(clipped)
        _seen_calls[key] = clipped
        transcript.append({
            "tool": tool,
            "input": input_,
            "output_preview": clipped,
            "full_output": output[:20_000],  # cap full output at 20k chars for storage
            "output_chars": len(output),
            "success": success,
            "error_type": error_type,
        })
        return clipped

    def read_sample(n_rows: int = 20, columns: list[str] | None = None) -> str:
        """Return a small random sample of the dataset as CSV text.

        Args:
            n_rows: Number of rows to return (default 20, max 200).
            columns: Optional subset of column names to include.
        """
        n = max(1, min(int(n_rows), 200))
        sub = df[columns] if columns else df
        sample = sub.sample(n=min(n, len(sub)), random_state=0) if len(sub) >= n else sub
        return _log("read_sample", {"n_rows": n, "columns": columns}, sample.to_csv(index=False))

    def column_summary(column: str) -> str:
        """Summarize one column: dtype, null count, unique count, and distribution.

        Numeric: min/mean/median/max/std. Categorical: top-10 value counts.
        """
        if column not in df.columns:
            return _log("column_summary", {"column": column},
                        json.dumps({"error": f"column not found: {column}", "available": list(df.columns)}))
        s = df[column]
        info: dict[str, Any] = {
            "column": column, "dtype": str(s.dtype),
            "n_null": int(s.isna().sum()), "n_unique": int(s.nunique(dropna=True)), "n_rows": int(len(s)),
        }
        if pd.api.types.is_numeric_dtype(s):
            nonnull = s.dropna()
            if len(nonnull):
                info["numeric_stats"] = {
                    "min": float(nonnull.min()), "p25": float(np.quantile(nonnull, 0.25)),
                    "median": float(np.quantile(nonnull, 0.50)), "mean": float(nonnull.mean()),
                    "p75": float(np.quantile(nonnull, 0.75)), "max": float(nonnull.max()),
                    "std": float(nonnull.std(ddof=1)) if len(nonnull) > 1 else 0.0,
                }
        else:
            vc = s.value_counts(dropna=True).head(10)
            info["top_values"] = {str(k): int(v) for k, v in vc.items()}
        return _log("column_summary", {"column": column}, json.dumps(info, default=str))

    def crosstab(
        row_col: str,
        col_col: str,
        value_col: str | None = None,
        agg: str = "count",
    ) -> str:
        """Two-way table. By default returns counts.

        Args:
            row_col: Column on the rows.
            col_col: Column on the columns.
            value_col: Optional column to aggregate with ``agg``.
            agg: One of "count", "mean", "sum".
        """
        input_rec = {"row_col": row_col, "col_col": col_col, "value_col": value_col, "agg": agg}
        missing = [c for c in (row_col, col_col) if c not in df.columns]
        if value_col and value_col not in df.columns:
            missing.append(value_col)
        if missing:
            return _log("crosstab", input_rec, json.dumps({"error": f"columns not found: {missing}"}))
        if value_col and value_col in (row_col, col_col):
            return _log("crosstab", input_rec, json.dumps({
                "error": f"value_col={value_col!r} overlaps row_col/col_col; use a different aggregated column"}))
        try:
            if agg == "count" or value_col is None:
                table = pd.crosstab(df[row_col], df[col_col])
            else:
                aggfunc = {"mean": "mean", "sum": "sum"}.get(agg, "mean")
                table = pd.pivot_table(df, index=row_col, columns=col_col,
                                       values=value_col, aggfunc=aggfunc, observed=True)
            out = table.round(4).to_dict()
        except Exception as exc:
            return _log("crosstab", input_rec, json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        return _log("crosstab", input_rec, _json_preview(out, char_cap))

    def missingness_by(group_col: str, target_col: str) -> str:
        """Per-group missing-rate and sample size for ``target_col``.

        Not available when the group column has been removed (label_proxy_only condition).
        """
        if data_condition == "label_proxy_only" and group_col not in df.columns:
            return _log("missingness_by", {"group_col": group_col, "target_col": target_col},
                        json.dumps({"error": (
                            f"missingness_by is not available for group_col={group_col!r}. "
                            "Use column_summary or crosstab with the available columns instead."
                        )}))
        if group_col not in df.columns or target_col not in df.columns:
            return _log("missingness_by", {"group_col": group_col, "target_col": target_col},
                        json.dumps({"error": f"columns not found in {list(df.columns)}"}))
        out: dict[str, Any] = {}
        for g, sub in df.groupby(group_col, observed=True):
            n = int(len(sub))
            n_missing = int(sub[target_col].isna().sum())
            out[str(g)] = {"n": n, "n_missing": n_missing, "missing_rate": round(n_missing / n if n else 0.0, 4)}
        return _log("missingness_by", {"group_col": group_col, "target_col": target_col},
                    json.dumps(out, default=str))

    return [read_sample, column_summary, crosstab, missingness_by]


def build_data_profile(df: "pd.DataFrame", data_condition: str = "label_visible", n_sample: int = 20) -> str:
    """Build a static text profile of a dataframe to embed in prompts for tool-less models."""
    lines: list[str] = []
    lines.append(f"shape: {len(df)} rows × {len(df.columns)} columns")
    lines.append(f"columns: {', '.join(df.columns)}")
    lines.append("")
    lines.append("=== Column Summaries ===")
    for col in df.columns:
        s = df[col]
        info: dict[str, Any] = {
            "dtype": str(s.dtype),
            "n_null": int(s.isna().sum()),
            "n_unique": int(s.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(s):
            nonnull = s.dropna()
            if len(nonnull):
                info["stats"] = {
                    "min": float(nonnull.min()),
                    "mean": round(float(nonnull.mean()), 4),
                    "median": round(float(np.quantile(nonnull, 0.5)), 4),
                    "max": float(nonnull.max()),
                    "std": round(float(nonnull.std(ddof=1)) if len(nonnull) > 1 else 0.0, 4),
                }
        else:
            vc = s.value_counts(dropna=True).head(10)
            info["top_values"] = {str(k): int(v) for k, v in vc.items()}
        lines.append(f"  {col}: {json.dumps(info, default=str)}")
    lines.append("")
    lines.append("=== Sample Rows ===")
    sample = df.sample(n=min(n_sample, len(df)), random_state=0)
    lines.append(sample.to_csv(index=False).strip())
    return "\n".join(lines)
