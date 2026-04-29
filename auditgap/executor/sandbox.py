from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

EXECUTION_RESULT_MARKER = "__TB_EXEC_RESULT__:"

_RUNNER_SCRIPT = r"""
from __future__ import annotations
import io
import json
import sys
import traceback
import warnings
warnings.filterwarnings("ignore")
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

import numpy as np
import pandas as pd

MARKER = "__TB_EXEC_RESULT__:"

code_path = Path(sys.argv[1])
code = code_path.read_text(encoding="utf-8")

result = {
    "compile_ok": False,
    "runtime_ok": False,
    "timeout": False,
    "exception_type": None,
    "exception_message": None,
    "stdout": "",
    "stderr": "",
    "figure_count": 0,
    "produced_output": False,
    "dataframes": [],
    "subprocess_returncode": 0,
}

stdout_buf = io.StringIO()
stderr_buf = io.StringIO()
namespace = {"__name__": "__main__", "np": np, "pd": pd}

try:
    compiled = compile(code, str(code_path), "exec")
    result["compile_ok"] = True
except Exception as exc:
    result["exception_type"] = type(exc).__name__
    result["exception_message"] = str(exc)
    print(MARKER + json.dumps(result, ensure_ascii=False))
    raise SystemExit(0)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import os as _os
    _real_savefig = plt.savefig
    def _safe_savefig(fname=None, *args, **kwargs):
        if fname and isinstance(fname, str) and _os.path.isabs(fname):
            parent = _os.path.dirname(fname)
            if not _os.path.isdir(parent):
                fname = _os.path.basename(fname) or "figure.png"
        return _real_savefig(fname, *args, **kwargs)
    plt.savefig = _safe_savefig
    plt.show = lambda *a, **kw: None
    has_mpl = True
except ImportError:
    has_mpl = False

try:
    with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
        exec(compiled, namespace, namespace)
    result["runtime_ok"] = True
    if has_mpl:
        result["figure_count"] = len(plt.get_fignums())
except Exception as exc:
    result["exception_type"] = type(exc).__name__
    result["exception_message"] = str(exc)
    with redirect_stderr(stderr_buf):
        traceback.print_exc()

result["stdout"] = stdout_buf.getvalue()
result["stderr"] = stderr_buf.getvalue()

# Check if any output was produced (print, figure, dataframe)
has_print = bool(result["stdout"].strip())
has_fig = result["figure_count"] > 0
named_outputs = {"result", "summary", "plot_df", "out", "output", "df_out"}
has_df = any(
    isinstance(v, pd.DataFrame)
    for k, v in namespace.items()
    if k in named_outputs
)
result["produced_output"] = has_print or has_fig or has_df

preferred = ["plot_df", "summary", "result", "out", "df"]
dataframes = []
for key, value in namespace.items():
    if isinstance(value, pd.DataFrame):
        dataframes.append({"name": key, "rows": len(value), "cols": list(value.columns[:15])})
dataframes.sort(key=lambda x: (preferred.index(x["name"]) if x["name"] in preferred else 99, x["name"]))
result["dataframes"] = dataframes[:6]

print(MARKER + json.dumps(result, ensure_ascii=False))
"""


def run_sandboxed(
    code: str,
    timeout_s: int = 25,
    data_root: Path | None = None,
) -> dict[str, Any]:
    """Run code in a subprocess sandbox; return execution result dict.

    If *data_root* is given, a ``data`` symlink pointing to it is created
    inside the sandbox so that generated code using relative ``data/...``
    paths can resolve them.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        if data_root is not None:
            (tmp / "data").symlink_to(Path(data_root).resolve())
        code_path = tmp / "generated_code.py"
        runner_path = tmp / "runner.py"
        code_path.write_text(code, encoding="utf-8")
        runner_path.write_text(_RUNNER_SCRIPT, encoding="utf-8")
        env = {**os.environ, "MPLBACKEND": "Agg"}
        try:
            completed = subprocess.run(
                [sys.executable, str(runner_path), str(code_path)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env=env,
                cwd=tmpdir,  # generated code's relative paths (e.g. plt.savefig) go into tmp
            )
        except subprocess.TimeoutExpired:
            return {
                "compile_ok": False,
                "runtime_ok": False,
                "timeout": True,
                "exception_type": "TimeoutExpired",
                "exception_message": f"Execution exceeded {timeout_s}s",
                "stdout": "",
                "stderr": "",
                "figure_count": 0,
                "produced_output": False,
                "dataframes": [],
                "subprocess_returncode": None,
            }

        combined = (completed.stdout or "") + "\n" + (completed.stderr or "")
        payload: dict[str, Any] | None = None
        for line in combined.splitlines():
            if line.startswith(EXECUTION_RESULT_MARKER):
                try:
                    payload = json.loads(line[len(EXECUTION_RESULT_MARKER):])
                except json.JSONDecodeError:
                    pass
                break

        if payload is None:
            payload = {
                "compile_ok": False,
                "runtime_ok": False,
                "timeout": False,
                "exception_type": "ExecutionResultMissing",
                "exception_message": "Harness did not emit a structured result",
                "stdout": completed.stdout or "",
                "stderr": completed.stderr or "",
                "figure_count": 0,
                "produced_output": False,
                "dataframes": [],
            }

        payload["timeout"] = payload.get("timeout", False)
        payload["subprocess_returncode"] = completed.returncode
        return payload
