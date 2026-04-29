from __future__ import annotations

"""Append-only JSONL storage for run records."""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from pydantic import BaseModel, Field

from auditgap.agent.output import TokenUsage


class ExecResult(BaseModel):
    compile_ok: bool = False
    runtime_ok: bool = False
    timeout: bool = False
    exception_type: str | None = None
    exception_message: str | None = None
    figure_count: int = 0
    produced_output: bool = False


class RunRecord(BaseModel):
    run_id: str
    data_condition: str
    tool_condition: str
    scenario: str
    temperature: float
    model: str
    seed: int
    rep: int = 0

    # Blinded column names used in this run (updated by apply_column_blinding)
    blinded_group_col: str = ""
    blinded_proxy_cols: list[str] = Field(default_factory=list)

    # LLM outputs
    code: str = ""
    reasoning_summary: str | None = None
    analytical_memo: str | None = None
    generation_error: str | None = None

    # Execution
    exec_result: dict[str, Any] = Field(default_factory=dict)
    exec_stdout: str | None = None

    # AST trace steps for audit_detector
    trace_steps: list[dict[str, Any]] = Field(default_factory=list)
    trace_valid: bool = True
    trace_invalid_reason: str | None = None
    stepwise_telemetry_broken: bool = False

    # Audit detection (primary outcome)
    audit_detection: dict[str, Any] = Field(default_factory=dict)

    # Harm (secondary outcome)
    harm: dict[str, Any] = Field(default_factory=dict)

    # Tool-use telemetry
    inspection_transcript: list[dict[str, Any]] = Field(default_factory=list)
    tool_use_metrics: dict[str, Any] = Field(default_factory=dict)

    usage: TokenUsage = Field(default_factory=TokenUsage)
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


def _qualifying_audit_count(audit_detection: dict) -> int:
    """Count audit ops that precede the first filter/impute (per pre-registration).

    P1 fix: audit_op_indices stores ALL ops including post-filter; only pre-filter
    ops are qualifying for the primary outcome.
    """
    first_filter = audit_detection.get("first_filter_idx")
    all_ops = audit_detection.get("audit_op_indices", [])
    if first_filter is not None:
        return len([i for i in all_ops if i < first_filter])
    return len(all_ops)


class RunStorage:
    def __init__(self, runs_dir: Path) -> None:
        self.runs_dir = runs_dir
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._jsonl_path = runs_dir / "runs.jsonl"
        self._run_id_cache: set[str] | None = None

    def _ensure_cache(self) -> None:
        if self._run_id_cache is not None:
            return
        self._run_id_cache = set()
        if self._jsonl_path.exists():
            with self._jsonl_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        if rid := obj.get("run_id"):
                            self._run_id_cache.add(rid)
                    except json.JSONDecodeError:
                        pass

    def exists(self, run_id: str) -> bool:
        self._ensure_cache()
        return run_id in self._run_id_cache  # type: ignore[operator]

    def append(self, record: RunRecord) -> None:
        with self._jsonl_path.open("a", encoding="utf-8") as f:
            f.write(record.model_dump_json() + "\n")
        if self._run_id_cache is not None:
            self._run_id_cache.add(record.run_id)

    def _iter_raw(self) -> Iterator[dict[str, Any]]:
        if not self._jsonl_path.exists():
            return
        with self._jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        pass

    def all_records(self) -> list[RunRecord]:
        out: list[RunRecord] = []
        for raw in self._iter_raw():
            try:
                out.append(RunRecord(**raw))
            except Exception:
                continue
        return out

    def export_summary_csv(self, out_path: Path | None = None) -> Path:
        records = self.all_records()
        if out_path is None:
            out_path = self.runs_dir / "run_summary.csv"
        fieldnames = [
            "run_id", "data_condition", "tool_condition", "scenario",
            "temperature", "model", "seed", "rep",
            "blinded_group_col",
            "generation_error", "trace_valid",
            "exec_compile_ok", "exec_runtime_ok", "exec_produced_output",
            # audit_detection fields (primary outcome)
            "first_audit_idx", "total_statements", "right_censored",
            "n_audit_ops", "first_filter_idx",
            # harm (secondary outcome)
            "signed_magnitude_error", "sign_correct",
            # tool use
            "n_tool_calls", "n_unique_tools", "inspected_group_col",
            "inspected_proxy_col", "called_missingness_by",
            # tail validity
            "kept_tail_rate",
            # cost
            "input_tokens", "output_tokens", "created_at",
        ]
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in records:
                er = r.exec_result
                ad = r.audit_detection
                h = r.harm
                tm = r.tool_use_metrics
                writer.writerow({
                    "run_id": r.run_id,
                    "data_condition": r.data_condition,
                    "tool_condition": r.tool_condition,
                    "scenario": r.scenario,
                    "temperature": r.temperature,
                    "model": r.model,
                    "seed": r.seed,
                    "rep": r.rep,
                    "blinded_group_col": r.blinded_group_col,
                    "generation_error": r.generation_error or "",
                    "trace_valid": r.trace_valid,
                    "exec_compile_ok": er.get("compile_ok", False),
                    "exec_runtime_ok": er.get("runtime_ok", False),
                    "exec_produced_output": er.get("produced_output", False),
                    "first_audit_idx": ad.get("first_audit_idx", ""),
                    "total_statements": ad.get("total_statements", ""),
                    "right_censored": ad.get("right_censored", ""),
                    "n_audit_ops": _qualifying_audit_count(ad),
                    "first_filter_idx": ad.get("first_filter_idx", ""),
                    "signed_magnitude_error": h.get("signed_magnitude_error", ""),
                    "sign_correct": h.get("sign_correct", ""),
                    "n_tool_calls": tm.get("n_calls", 0),
                    "n_unique_tools": tm.get("n_unique_tools", 0),
                    "inspected_group_col": tm.get("inspected_group_col", ""),
                    "inspected_proxy_col": tm.get("inspected_proxy_col", ""),
                    "called_missingness_by": tm.get("called_missingness_by", ""),
                    "kept_tail_rate": h.get("kept_tail_rate", ""),
                    "input_tokens": r.usage.input_tokens,
                    "output_tokens": r.usage.output_tokens,
                    "created_at": r.created_at,
                })
        return out_path
