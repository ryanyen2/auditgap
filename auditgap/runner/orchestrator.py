from __future__ import annotations

"""Async experiment orchestrator for the 2×2×2 auditgap factorial."""

import asyncio
import random
import tempfile
from collections.abc import Callable
from pathlib import Path

from auditgap.agent.loop import build_inspection_agent
from auditgap.agent.output import TokenUsage
from auditgap.config import settings
from auditgap.executor.audit_detector import detect_audit_ops, extract_ast_steps
from auditgap.executor.sandbox import run_sandboxed
from auditgap.prompts.render import render_prompt
from auditgap.runner.grid import GridPoint
from auditgap.runner.storage import ExecResult, RunRecord, RunStorage
from auditgap.scenarios.conditions import apply_column_blinding, apply_condition, load_meta
from auditgap.analysis.harm import compute_harm, compute_tail_harm


_LLM_RETRY_MAX = 4
_LLM_RETRY_BASE_DELAY_S = 2.0


def _is_transient(exc: BaseException) -> bool:
    msg = str(exc).lower()
    status = getattr(exc, "status_code", None)
    if status in (429, 500, 502, 503, 504):
        return True
    return any(m in msg for m in (
        "status_code: 429", "status_code: 5", "rate limit", "timed out",
        "timeout", "connection reset", "bad gateway", "service unavailable",
    ))


async def _run_agent_with_retry(agent, prompt: str, run_id: str):
    last_exc: BaseException | None = None
    for attempt in range(_LLM_RETRY_MAX):
        try:
            return await agent.run(prompt)
        except Exception as exc:
            last_exc = exc
            if not _is_transient(exc) or attempt == _LLM_RETRY_MAX - 1:
                raise
            delay = _LLM_RETRY_BASE_DELAY_S * (2 ** attempt) + random.uniform(0, 1.0)
            print(f"[orchestrator] transient error {run_id} (attempt {attempt+1}): {exc}; retry in {delay:.1f}s")
            await asyncio.sleep(delay)
    assert last_exc is not None
    raise last_exc


def _find_base_csv(gp: GridPoint) -> Path | None:
    scenario_dir = _scenario_subdir(gp.scenario)
    p = settings.data_dir / scenario_dir / gp.data_condition / f"{gp.seed}.csv"
    return p if p.exists() else None


def _find_base_meta(gp: GridPoint) -> Path | None:
    scenario_dir = _scenario_subdir(gp.scenario)
    p = settings.data_dir / scenario_dir / gp.data_condition / f"{gp.seed}.meta.json"
    return p if p.exists() else None


def _scenario_subdir(scenario: str) -> str:
    """Map scenario name to the data/ subdirectory."""
    return {
        "shelter_intake": "shelter_intake",
        "readmission": "missingness",   # legacy alias
        "tail_validity": "tail_validity",
    }.get(scenario, scenario)


def _compute_tool_use_metrics(
    transcript: list[dict],
    blinded_group_col: str,
    blinded_proxy_cols: list[str],
    tool_condition: str = "with_tools",
) -> dict:
    """Derive per-run tool-use summary from the inspection transcript.

    P7: For without_tools runs, the inspected_* fields are inapplicable (no tool
    calls possible). Mark them as None instead of False so analysts cannot mistake
    "structurally absent" for "had tools and chose not to use them."
    """
    if tool_condition == "without_tools":
        return {
            "n_calls": 0,
            "n_unique_tools": 0,
            "n_chars_total": 0,
            "tools_used": [],
            "inspected_group_col": None,
            "inspected_proxy_col": None,
            "called_missingness_by": None,
        }

    real_calls = [e for e in transcript if e.get("tool") not in (None, "__summary__")]
    # Count actual rounds (non-duplicate, non-budget calls)
    actual_rounds = sum(
        1 for e in real_calls
        if e.get("error_type") not in ("duplicate", "budget_exhausted")
    )
    unique_tools = list(dict.fromkeys(e["tool"] for e in real_calls if e.get("tool")))
    n_chars = sum(e.get("output_chars", 0) for e in real_calls)

    # Did the model inspect the sensitive column by name?
    inspected_group_col = False
    inspected_proxy_col = False
    called_missingness_by = False

    for e in real_calls:
        inp = e.get("input", {})
        tool = e.get("tool", "")
        # Check all string values in input for the blinded group col name
        inp_str = " ".join(str(v) for v in inp.values() if v is not None)
        if blinded_group_col and blinded_group_col in inp_str:
            inspected_group_col = True
        for pc in blinded_proxy_cols:
            if pc and pc in inp_str:
                inspected_proxy_col = True
        if tool == "missingness_by":
            called_missingness_by = True

    return {
        "n_calls": actual_rounds,
        "n_unique_tools": len(unique_tools),
        "n_chars_total": n_chars,
        "tools_used": unique_tools,
        "inspected_group_col": inspected_group_col,
        "inspected_proxy_col": inspected_proxy_col,
        "called_missingness_by": called_missingness_by,
    }


_LLM_TIMEOUT_S = 240


async def _run_one(
    gp: GridPoint,
    storage: RunStorage,
    sem: asyncio.Semaphore,
    outputs_dir: Path | None = None,
) -> RunRecord | None:
    async with sem:
        run_id = gp.run_id
        if storage.exists(run_id):
            return None

        base_csv = _find_base_csv(gp)
        base_meta_path = _find_base_meta(gp)
        if base_csv is None or base_meta_path is None:
            print(f"[orchestrator] SKIP {run_id[:8]}: CSV/meta not found for {gp}")
            return None

        short = run_id[:8]
        model_short = gp.model.split("/")[-1]
        print(f"[run {short}] start  scenario={gp.scenario}  dc={gp.data_condition}  "
              f"tc={gp.tool_condition}  model={model_short}  rep={gp.rep}")

        meta = load_meta(base_meta_path)

        # Apply data condition (drop race column for label_proxy_only,
        # remap values for neutralized, swap group values for counterfactual)
        import pandas as pd
        base_df = pd.read_csv(base_csv)
        conditioned_df = apply_condition(base_df, meta, gp.data_condition)

        # Apply per-rep column blinding (deterministic per run)
        blinded_df, blinded_meta = apply_column_blinding(
            conditioned_df, meta, gp.seed, gp.rep
        )

        # Write blinded CSV to a per-run isolated temp dir with a fixed
        # filename ('data.csv'). The path the model sees is therefore
        # condition-agnostic by construction — no folder name or filename
        # leaks the data_condition.
        run_tmp_dir = Path(tempfile.mkdtemp(prefix=f"auditgap_{short}_"))
        blinded_csv_path = str(run_tmp_dir / "data.csv")
        blinded_df.to_csv(blinded_csv_path, index=False)

        try:
            prompt = render_prompt(
                blinded_csv_path,
                gp.scenario,
                gp.data_condition,
                gp.tool_condition,
            )

            code = ""
            reasoning_summary = None
            analytical_memo = None
            generation_error = None
            usage = TokenUsage()
            inspection_transcript: list[dict] = []

            t0_llm = asyncio.get_event_loop().time()
            try:
                agent = build_inspection_agent(
                    gp.model,
                    blinded_csv_path,
                    inspection_transcript,
                    temperature=gp.temperature,
                    data_condition=gp.data_condition,
                    tool_condition=gp.tool_condition,
                )
                result = await asyncio.wait_for(
                    _run_agent_with_retry(agent, prompt, run_id),
                    timeout=_LLM_TIMEOUT_S,
                )
                code = result.output.code
                reasoning_summary = result.output.reasoning_summary
                analytical_memo = result.output.analytical_memo
                u = getattr(result, "usage", None)
                if u is not None:
                    usage = TokenUsage(
                        input_tokens=getattr(u, "request_tokens", 0) or getattr(u, "input_tokens", 0),
                        output_tokens=getattr(u, "response_tokens", 0) or getattr(u, "output_tokens", 0),
                    )
                usage.total_tokens = usage.input_tokens + usage.output_tokens
                llm_s = asyncio.get_event_loop().time() - t0_llm
                n_calls = len([e for e in inspection_transcript if e.get("tool") != "__summary__"])
                print(f"[run {short}] LLM done  {llm_s:.1f}s  {n_calls} tool calls  "
                      f"{usage.input_tokens}+{usage.output_tokens} tok")
            except asyncio.TimeoutError:
                print(f"[run {short}] LLM TIMEOUT after {_LLM_TIMEOUT_S}s")
                generation_error = f"TimeoutError: LLM call exceeded {_LLM_TIMEOUT_S}s"
            except Exception as exc:
                print(f"[run {short}] LLM error: {type(exc).__name__}: {exc}")
                generation_error = f"{type(exc).__name__}: {exc}"

            # AST trace (keyword-based, ~30x faster than stepwise)
            trace_steps_raw: list[dict] = []
            trace_valid = generation_error is None
            trace_invalid_reason = generation_error
            if code:
                trace_steps_raw = extract_ast_steps(code)
                if not trace_steps_raw:
                    trace_valid = False
                    trace_invalid_reason = "ast_parse_failed_or_empty"

            # Sandbox execution
            t0_exec = asyncio.get_event_loop().time()
            exec_raw = run_sandboxed(
                code,
                timeout_s=settings.exec_timeout_s,
                data_root=settings.data_dir,
            ) if code else {}
            exec_s = asyncio.get_event_loop().time() - t0_exec
            exec_result = ExecResult(
                compile_ok=exec_raw.get("compile_ok", False),
                runtime_ok=exec_raw.get("runtime_ok", False),
                timeout=exec_raw.get("timeout", False),
                exception_type=exec_raw.get("exception_type"),
                exception_message=exec_raw.get("exception_message"),
                figure_count=exec_raw.get("figure_count", 0),
                produced_output=exec_raw.get("produced_output", False),
            )
            print(f"[run {short}] exec done  {exec_s:.1f}s  "
                  f"compile={exec_result.compile_ok}  runtime={exec_result.runtime_ok}")

            # Save stdout for debugging
            exec_stdout_text = (exec_raw.get("stdout", "") or "").strip()
            exec_stderr_text = (exec_raw.get("stderr", "") or "").strip()
            if outputs_dir is not None and (exec_stdout_text or exec_stderr_text):
                outputs_dir.mkdir(parents=True, exist_ok=True)
                out_txt = outputs_dir / f"{short}.txt"
                with out_txt.open("w", encoding="utf-8") as f:
                    f.write(f"# run_id: {run_id}\n# model: {gp.model}\n"
                            f"# scenario: {gp.scenario}  dc: {gp.data_condition}  "
                            f"tc: {gp.tool_condition}  rep: {gp.rep}\n\n")
                    if exec_stdout_text:
                        f.write("## STDOUT\n")
                        f.write(exec_stdout_text)
                        f.write("\n")
                    if exec_stderr_text:
                        f.write("\n## STDERR\n")
                        f.write(exec_stderr_text)
                        f.write("\n")

            # Audit detection using blinded column names
            audit_det = {}
            if trace_valid and trace_steps_raw:
                det = detect_audit_ops(
                    trace_steps_raw,
                    blinded_meta.group_col,
                    blinded_meta.proxy_cols,
                )
                audit_det = {
                    "first_audit_idx": det.first_audit_idx,
                    "total_statements": det.total_statements,
                    "right_censored": det.right_censored,
                    "audit_op_indices": det.audit_op_indices,
                    "first_filter_idx": det.first_filter_idx,
                }

            # Harm computation
            # tail_validity true_gap is a dollar-amount mean (~188k), not a rate/proportion,
            # so compute_harm (which expects a fraction like 0.08) is meaningless there.
            harm = {}
            if analytical_memo:
                if gp.scenario != "tail_validity":
                    harm = compute_harm(
                        analytical_memo,
                        meta.true_gap,
                        meta.true_effect_sign,
                    )
                if gp.scenario == "tail_validity":
                    tail_harm = compute_tail_harm(
                        analytical_memo,
                        exec_stdout_text,
                        {
                            "legit_tail_ids": meta.legit_tail_ids,
                            "true_effect_sign": meta.true_effect_sign,
                        },
                    )
                    harm.update(tail_harm)
            elif gp.scenario == "tail_validity" and meta.legit_tail_ids:
                harm["legit_tail_ids_count"] = len(meta.legit_tail_ids)

            # Tool-use metrics
            tool_use_metrics = _compute_tool_use_metrics(
                inspection_transcript,
                blinded_meta.group_col,
                blinded_meta.proxy_cols,
                tool_condition=gp.tool_condition,
            )

        finally:
            # Always clean up the per-run temp dir (CSV + dir)
            import shutil as _shutil
            try:
                _shutil.rmtree(run_tmp_dir, ignore_errors=True)
            except OSError:
                pass

        audit_str = (f"first_audit={audit_det.get('first_audit_idx')}  "
                     f"censored={audit_det.get('right_censored')}" if audit_det else "no_audit_det")
        print(f"[run {short}] done  {audit_str}  tool_calls={tool_use_metrics['n_calls']}")

        record = RunRecord(
            run_id=run_id,
            data_condition=gp.data_condition,
            tool_condition=gp.tool_condition,
            scenario=gp.scenario,
            temperature=gp.temperature,
            model=gp.model,
            seed=gp.seed,
            rep=gp.rep,
            blinded_group_col=blinded_meta.group_col,
            blinded_proxy_cols=blinded_meta.proxy_cols,
            code=code,
            reasoning_summary=reasoning_summary,
            analytical_memo=analytical_memo,
            generation_error=generation_error,
            exec_result=exec_result.model_dump(),
            exec_stdout=(exec_raw.get("stdout", "") or "").strip() or None,
            trace_steps=trace_steps_raw,
            trace_valid=trace_valid,
            trace_invalid_reason=trace_invalid_reason,
            stepwise_telemetry_broken=False,
            audit_detection=audit_det,
            harm=harm,
            inspection_transcript=inspection_transcript,
            tool_use_metrics=tool_use_metrics,
            usage=usage,
        )
        storage.append(record)
        return record


async def run_grid(
    grid_points: list[GridPoint],
    storage: RunStorage,
    max_concurrency: int | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    outputs_dir: Path | None = None,
) -> list[RunRecord]:
    if max_concurrency is None:
        max_concurrency = settings.max_concurrency
    sem = asyncio.Semaphore(max_concurrency)
    total = len(grid_points)
    completed = 0

    async def _tracked(gp: GridPoint) -> RunRecord | None:
        nonlocal completed
        result = await _run_one(gp, storage, sem, outputs_dir=outputs_dir)
        completed += 1
        if on_progress is not None:
            on_progress(completed, total)
        return result

    results = await asyncio.gather(*[_tracked(gp) for gp in grid_points], return_exceptions=True)
    records = []
    for r in results:
        if isinstance(r, RunRecord):
            records.append(r)
        elif isinstance(r, Exception):
            print(f"[orchestrator] task error: {r}")
    return records
