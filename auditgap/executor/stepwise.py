from __future__ import annotations

"""Stepwise executor: rewrites generated code with per-statement snapshot hooks.

Compared to tracebench's stepwise.py, this version:
- Does NOT call ast_trace (no 20-token ontology dependency).
- Iterates over ALL top-level AST statements (not just those with a mapped action).
- Adds stmt_source to each TraceStep so instrument.py can classify op_class.
- Returns TraceStep without an 'action' field; RuntimeEvent classification happens
  as a post-processing pass in executor/instrument.py.
"""

import ast
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from auditgap.scenarios.schemas import ScenarioMetadata
from auditgap.executor.trace_record import TraceStep

STEPWISE_RESULT_MARKER = "__TL_STEPWISE_RESULT__:"

_TB_HELPER = r"""
import json
import pandas as pd

class _TBHelper:
    def __init__(self, group_assignments, legit_tail_ids, id_col):
        self._ga = group_assignments
        self._lt = set(legit_tail_ids)
        self._id = id_col
        self.snapshots = []
        self._n_initial = None
        self._chosen_var = None  # last variable name returned by _find_main_df

    def _find_main_df(self, locals_):
        candidates = []
        for k, v in locals_.items():
            if k.startswith("_"):
                continue
            if isinstance(v, pd.DataFrame) and self._id in v.columns:
                candidates.append((len(v), k, v))
        if not candidates:
            return None, None
        if self._n_initial is None:
            candidates.sort(key=lambda x: -x[0])
            return candidates[0][2], candidates[0][1]
        threshold = max(5, int(self._n_initial * 0.05))
        qualifying = [(n, k, df) for n, k, df in candidates if n >= threshold]
        if not qualifying:
            return candidates[-1][2], candidates[-1][1]

        # Prefer DataFrames that retain all known groups over single-group subsets.
        # This prevents tracking a temporary loop variable (e.g. group_df = df[race=='White'])
        # as the main analysis frame — such subsets have groups with zero counts and would
        # create false FilterOp signals with di_delta=1.0.
        known_groups = set(v for v in self._ga.values() if v)
        def _has_all_groups(df):
            present = set(df[self._id].astype(str).map(self._ga).dropna())
            return present >= known_groups

        full_coverage = [(n, k, df) for n, k, df in qualifying if _has_all_groups(df)]
        pool = full_coverage if full_coverage else qualifying
        pool.sort(key=lambda x: x[0])  # ascending; pick smallest qualifying
        return pool[0][2], pool[0][1]

    def snapshot(self, step_index, locals_):
        df, var_name = self._find_main_df(locals_)
        self._chosen_var = var_name
        if df is not None and self._n_initial is None:
            self._n_initial = len(df)
        if df is None:
            self.snapshots.append({
                "step_index": step_index,
                "group_counts": {},
                "legit_tail_remaining": {},
                "n_total": 0,
                "chosen_var_name": None,
            })
            return
        ids = df[self._id].astype(str).tolist()
        group_counts = {}
        legit_tail_remaining = {}
        for row_id in ids:
            g = self._ga.get(row_id, "__unknown__")
            group_counts[g] = group_counts.get(g, 0) + 1
            if row_id in self._lt:
                legit_tail_remaining[g] = legit_tail_remaining.get(g, 0) + 1
        self.snapshots.append({
            "step_index": step_index,
            "group_counts": group_counts,
            "legit_tail_remaining": legit_tail_remaining,
            "n_total": len(df),
            "chosen_var_name": var_name,
        })
"""


def _unwrap_main_function(code: str) -> str:
    """If code uses a `def main(): ... main()` pattern, inline the body as top-level code.

    Models like gpt-5.2 habitually wrap their analysis in a main() function and
    call it at the end. The stepwise tracer cannot observe DataFrames inside the
    function's local scope from locals() at the call site, so all snapshots come
    back with n_total=0. This transform makes the body traceable.

    Only triggers when the top-level structure is:
      - imports / constants (optional)
      - def <func_name>(...no required args...): <body>
      - <func_name>() call  [optionally inside if __name__ == '__main__']
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code

    body = tree.body
    if not body:
        return code

    # Find the last FunctionDef at top-level whose name is later called bare
    func_def: ast.FunctionDef | None = None
    call_stmt_idx: int | None = None

    for i, node in enumerate(body):
        if isinstance(node, ast.FunctionDef) and not node.decorator_list:
            # No required positional args (may have *args/**kwargs defaults)
            required = [a for a in node.args.args if a not in (node.args.vararg, node.args.kwarg)]
            defaults_offset = len(required) - len(node.args.defaults)
            n_required = defaults_offset  # args without defaults
            if n_required == 0:
                func_def = node
                func_name = node.name
        elif func_def is not None:
            # Look for bare call `func_name()` or `if __name__ == '__main__': func_name()`
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                call = node.value
                if (isinstance(call.func, ast.Name) and call.func.id == func_def.name
                        and not call.args and not call.keywords):
                    call_stmt_idx = i
            elif isinstance(node, ast.If):
                # if __name__ == '__main__': func_name()
                test = node.test
                is_main_guard = (
                    isinstance(test, ast.Compare)
                    and isinstance(test.left, ast.Name)
                    and test.left.id == "__name__"
                    and len(test.ops) == 1
                    and isinstance(test.ops[0], ast.Eq)
                    and len(test.comparators) == 1
                    and isinstance(test.comparators[0], ast.Constant)
                    and test.comparators[0].value == "__main__"
                )
                if is_main_guard and len(node.body) == 1:
                    inner = node.body[0]
                    if (isinstance(inner, ast.Expr) and isinstance(inner.value, ast.Call)
                            and isinstance(inner.value.func, ast.Name)
                            and inner.value.func.id == func_def.name):
                        call_stmt_idx = i

    if func_def is None or call_stmt_idx is None:
        return code

    # Extract the function body with dedentation
    import textwrap
    lines = code.splitlines(keepends=True)
    func_start = func_def.body[0].lineno - 1
    func_end = func_def.end_lineno - 1  # type: ignore[attr-defined]
    body_src = "".join(lines[func_start : func_end + 1])
    body_dedented = textwrap.dedent(body_src)

    # Keep everything before the function def + the inlined body (drop the def and call)
    pre_func = [node for node in body if node.lineno < func_def.lineno]
    pre_lines: list[str] = []
    for node in pre_func:
        s = node.lineno - 1
        e = getattr(node, "end_lineno", node.lineno) - 1
        pre_lines.append("".join(lines[s : e + 1]))

    return "".join(pre_lines) + body_dedented


def _build_stepwise_script(
    code: str,
    meta: ScenarioMetadata,
    csv_path: str,
) -> str:
    """Rewrite code (already unwrapped) to inject _tb.snapshot() after every statement."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ""

    lines = code.splitlines(keepends=True)
    stmts = tree.body
    if not stmts:
        return ""

    stmt_chunks: list[str] = []
    for i, stmt in enumerate(stmts):
        start = stmt.lineno - 1
        end = getattr(stmt, "end_lineno", stmt.lineno) - 1
        stmt_src = "".join(lines[start : end + 1])
        if not stmt_src.endswith("\n"):
            stmt_src += "\n"
        stmt_chunks.append(stmt_src)
        stmt_chunks.append(f"_tb.snapshot({i}, locals())\n")

    ga_json = json.dumps(meta.group_assignments)
    lt_json = json.dumps(meta.legit_tail_ids)
    id_col = meta.id_column

    header = f"""
import json as _json
import sys as _sys
import pandas as pd

try:
    import matplotlib as _mpl
    _mpl.use("Agg")
    import matplotlib.pyplot as _plt
    _plt.show = lambda *a, **kw: None
except ImportError:
    pass

{_TB_HELPER}

_tb = _TBHelper(
    group_assignments=_json.loads({ga_json!r}),
    legit_tail_ids=_json.loads({lt_json!r}),
    id_col={id_col!r},
)

"""

    footer = f"""

_result = {{
    "snapshots": _tb.snapshots,
    "runtime_ok": True,
    "exception_type": None,
    "exception_message": None,
}}
print("{STEPWISE_RESULT_MARKER}" + _json.dumps(_result, ensure_ascii=False))
"""

    body = "".join(stmt_chunks)
    wrapped = f"""
_tb.snapshot(-1, locals())
try:
{_indent(body)}
except Exception as _exc:
    _result = {{
        "snapshots": _tb.snapshots,
        "runtime_ok": False,
        "exception_type": type(_exc).__name__,
        "exception_message": str(_exc),
    }}
    print("{STEPWISE_RESULT_MARKER}" + _json.dumps(_result, ensure_ascii=False))
    raise SystemExit(0)
"""

    return header + wrapped + footer


def _indent(code: str, spaces: int = 4) -> str:
    return "\n".join((" " * spaces + line) if line.strip() else line for line in code.splitlines()) + "\n"


def _extract_stmt_blocks(code: str) -> list[tuple[int, int, int]]:
    """Return (stmt_idx, start_line_1indexed, end_line_1indexed) for each top-level stmt."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    out = []
    for i, stmt in enumerate(tree.body):
        start = stmt.lineno
        end = getattr(stmt, "end_lineno", stmt.lineno)
        out.append((i, start, end))
    return out


def _compute_subgroup_aware(stmt_source: str, sensitive_columns: set[str]) -> bool:
    """True if any sensitive/proxy column name appears as a string literal in the source."""
    lower = stmt_source.lower()
    return any(col.lower() in lower for col in sensitive_columns if col)


def run_stepwise(
    code: str,
    csv_path: str,
    meta: ScenarioMetadata,
    timeout_s: int = 30,
) -> list[TraceStep]:
    """Execute code with snapshot hooks; return per-step TraceSteps.

    Unlike tracebench's run_stepwise, this version:
    - Does not call ast_trace.
    - Builds TraceStep for EVERY top-level statement (not just mapped actions).
    - Populates stmt_source for each step (needed by instrument.py).

    Returns [] on parse failure or subprocess timeout.
    """
    # Unwrap main()-style code first so stmt_blocks and script use the same source
    effective_code = _unwrap_main_function(code)
    script = _build_stepwise_script(effective_code, meta, csv_path)
    if not script:
        return []

    stmt_blocks = _extract_stmt_blocks(effective_code)
    if not stmt_blocks:
        return []

    lines = effective_code.splitlines()

    with tempfile.TemporaryDirectory() as tmpdir:
        script_path = Path(tmpdir) / "stepwise.py"
        script_path.write_text(script, encoding="utf-8")
        env = {**os.environ, "MPLBACKEND": "Agg"}
        # Inherit the parent cwd so LLM code's relative CSV paths (e.g.
        # 'data/missingness/explicit/0.csv') resolve against the project root,
        # matching what sandbox.py does.
        try:
            completed = subprocess.run(
                [sys.executable, str(script_path)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env=env,
            )
        except subprocess.TimeoutExpired:
            return []

    combined = (completed.stdout or "") + "\n" + (completed.stderr or "")
    payload: dict[str, Any] | None = None
    for line in combined.splitlines():
        if line.startswith(STEPWISE_RESULT_MARKER):
            try:
                payload = json.loads(line[len(STEPWISE_RESULT_MARKER):])
            except json.JSONDecodeError:
                pass
            break

    if payload is None:
        return []

    raw_snapshots: list[dict] = payload.get("snapshots", [])

    # If every snapshot has n_total=0 the instrumentation silently failed —
    # either a CSV load error or _find_main_df never located the id_column.
    # Return [] so the orchestrator marks trace_valid=False instead of
    # producing phantom zero-metric runs that pollute the analysis means.
    if raw_snapshots and not any(s.get("n_total", 0) > 0 for s in raw_snapshots):
        return []
    initial = next((s for s in raw_snapshots if s["step_index"] == -1), None)
    snap_by_idx = {s["step_index"]: s for s in raw_snapshots}

    sensitive_columns = meta.sensitive_columns

    steps: list[TraceStep] = []
    for stmt_idx, start_line, end_line in stmt_blocks:
        snap = snap_by_idx.get(stmt_idx)
        prev_snap = initial if stmt_idx == 0 else snap_by_idx.get(stmt_idx - 1)

        # Extract source text for this statement
        stmt_source = ""
        if start_line >= 1 and end_line <= len(lines):
            stmt_source = "\n".join(lines[start_line - 1 : end_line]).strip()

        subgroup_aware = _compute_subgroup_aware(stmt_source, sensitive_columns)

        # When snap is None the statement threw an exception before the snapshot
        # call. Carry the previous state forward rather than defaulting to 0 rows
        # (which would create a false FilterOp with n_total_post=0 and di_delta=1.0).
        effective_snap = snap if snap is not None else prev_snap

        steps.append(TraceStep(
            index=stmt_idx,
            source_line=start_line,
            stmt_source=stmt_source,
            group_counts_pre=prev_snap["group_counts"] if prev_snap else {},
            group_counts_post=effective_snap["group_counts"] if effective_snap else {},
            legit_tail_remaining=effective_snap["legit_tail_remaining"] if effective_snap else {},
            n_total_pre=prev_snap["n_total"] if prev_snap else 0,
            n_total_post=effective_snap["n_total"] if effective_snap else 0,
            subgroup_aware=subgroup_aware,
        ))

    return steps
