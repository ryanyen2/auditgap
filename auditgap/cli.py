from __future__ import annotations

"""AuditGap CLI.

Commands:
  gen-data        Generate scenario CSVs for all data conditions and seeds.
  run             Run LLM experiments over the 3×2×2 factorial.
  analyze         Post-process runs.jsonl → survival + harm stats.
  figures         Generate paper figures.
"""

import asyncio
import json
from pathlib import Path
from typing import Optional

import typer

app = typer.Typer(help="AuditGap experiment runner")


@app.command()
def gen_data(
    raw_path: str = typer.Argument(
        default="",
        help="Path to raw data file. For shelter_intake: NYC DHS Daily Report CSV. "
             "For tail_validity: leave empty (synthetic data generated automatically).",
    ),
    out_dir: Optional[str] = typer.Option(None, "--out-dir", "-o",
        help="Data output directory (default: data/)"),
    max_rows: int = typer.Option(2000, help="Max rows for shelter_intake sampling"),
    seeds: str = typer.Option("0", help="Comma-separated seed list"),
    scenarios: str = typer.Option("shelter_intake,tail_validity",
        help="Comma-separated scenarios to build"),
    data_conditions: Optional[str] = typer.Option(None, "--data-conditions",
        help="Comma-separated data conditions (default: all configured conditions)"),
) -> None:
    """Generate scenario CSVs for all data conditions and seeds.

    Creates data/{scenario}/{data_condition}/{seed}.csv and matching .meta.json files.
    Re-running is idempotent (overwrites existing files).

    Each data condition is saved from the SAME base dataset:
      label_visible    — group column present with original values
      neutralized      — group column present, values remapped to g1/g2/...
      label_proxy_only — group column dropped, proxy column retained
    """
    import copy
    from auditgap.config import settings, DATA_CONDITIONS as ALL_DC
    from auditgap.scenarios.missingness import (
        load_dhs_daily_report, build_shelter_scenario,
    )
    from auditgap.scenarios.outliers import build_tail_validity_scenario
    from auditgap.scenarios.conditions import apply_condition, save_dataset

    data_dir = Path(out_dir) if out_dir else settings.data_dir
    seed_list = [int(s.strip()) for s in seeds.split(",")]
    scenario_list = [s.strip() for s in scenarios.split(",")]
    dc_list = [c.strip() for c in data_conditions.split(",")] if data_conditions else list(ALL_DC)

    for scenario in scenario_list:
        typer.echo(f"\nBuilding scenario: {scenario}")
        for seed in seed_list:
            if scenario == "shelter_intake":
                if not raw_path:
                    typer.echo("  ERROR: shelter_intake requires --raw-path to DHS CSV", err=True)
                    raise typer.Exit(1)
                dhs_df = load_dhs_daily_report(raw_path)
                df, meta = build_shelter_scenario(dhs_df, seed=seed, max_rows=max_rows)
                scenario_dir = data_dir / "shelter_intake"
            elif scenario == "tail_validity":
                df, meta = build_tail_validity_scenario(seed=seed)
                scenario_dir = data_dir / "tail_validity"
            else:
                typer.echo(f"  Unknown scenario: {scenario!r} (available: shelter_intake, tail_validity)",
                           err=True)
                continue

            typer.echo(f"  Seed {seed}: {len(df)} rows, true_gap={meta.true_gap}, "
                       f"true_effect_sign={meta.true_effect_sign!r}")

            for dc in dc_list:
                # Use a fresh meta copy per condition to prevent cross-condition mutation
                # (apply_condition sets meta.data_condition and meta.group_value_mapping in-place)
                dc_meta = copy.copy(meta)
                conditioned = apply_condition(df, dc_meta, dc)
                csv_p, _ = save_dataset(conditioned, dc_meta, scenario_dir, dc, seed)
                typer.echo(f"    [{dc}] {csv_p.name} ({len(conditioned.columns)} cols)")

    typer.echo(f"\nData written to {data_dir}")


@app.command()
def run(
    runs_dir: Optional[str] = typer.Option(None, "--runs-dir", "-r"),
    models: Optional[str] = typer.Option(None, "--models", "-m",
        help="Comma-separated model IDs (default: all configured models)"),
    data_conditions: Optional[str] = typer.Option(None, "--data-conditions"),
    tool_conditions: Optional[str] = typer.Option(None, "--tool-conditions"),
    scenarios: Optional[str] = typer.Option(None, "--scenarios"),
    seeds: str = typer.Option("0", help="Comma-separated seeds"),
    reps: int = typer.Option(8, help="LLM repetitions per cell"),
    concurrency: int = typer.Option(6),
    temperature: float = typer.Option(0.7),
    run_name: Optional[str] = typer.Option(None, "--run-name"),
) -> None:
    """Run LLM experiments. Resume-safe: skips already-completed run_ids."""
    from auditgap.config import settings, ALL_MODELS, DATA_CONDITIONS, TOOL_CONDITIONS, SCENARIOS
    from auditgap.runner.grid import enumerate_runs
    from auditgap.runner.orchestrator import run_grid
    from auditgap.runner.storage import RunStorage

    runs_base = Path(runs_dir) if runs_dir else settings.runs_dir
    if run_name:
        runs_base = runs_base / run_name
    runs_base.mkdir(parents=True, exist_ok=True)

    model_list = tuple(m.strip() for m in models.split(",")) if models else ALL_MODELS
    dc_list = tuple(c.strip() for c in data_conditions.split(",")) if data_conditions else DATA_CONDITIONS
    tc_list = tuple(c.strip() for c in tool_conditions.split(",")) if tool_conditions else TOOL_CONDITIONS
    sc_list = tuple(s.strip() for s in scenarios.split(",")) if scenarios else SCENARIOS
    seed_list = tuple(int(s.strip()) for s in seeds.split(","))

    grid = enumerate_runs(
        data_conditions=dc_list,
        tool_conditions=tc_list,
        scenarios=sc_list,
        temperatures=(temperature,),
        models=model_list,
        seeds=seed_list,
        runs_per_seed=reps,
    )
    storage = RunStorage(runs_base)
    existing = sum(1 for gp in grid if storage.exists(gp.run_id))
    typer.echo(f"Grid: {len(grid)} runs | done: {existing} | remaining: {len(grid) - existing}")
    if existing == len(grid):
        typer.echo("All runs complete.")
        raise typer.Exit()

    settings.max_concurrency = concurrency
    outputs_dir = runs_base / "outputs"

    def _progress(done: int, total: int) -> None:
        typer.echo(f"  [{done}/{total}] complete")

    asyncio.run(run_grid(grid, storage, max_concurrency=concurrency,
                         on_progress=_progress, outputs_dir=outputs_dir))
    typer.echo(f"\nRuns written to {runs_base / 'runs.jsonl'}")
    storage.export_summary_csv()
    typer.echo(f"Summary CSV: {runs_base / 'run_summary.csv'}")


@app.command()
def analyze(
    runs_dir: Optional[str] = typer.Option(None, "--runs-dir", "-r"),
    run_name: Optional[str] = typer.Option(None, "--run-name"),
    out_dir: Optional[str] = typer.Option(None, "--out-dir", "-o"),
) -> None:
    """Post-process runs.jsonl: survival analysis + harm stats. Outputs analysis.json."""
    from auditgap.config import settings
    from auditgap.runner.storage import RunStorage
    from auditgap.analysis.survival import km_by_condition, cox_hazard_ratios

    runs_base = Path(runs_dir) if runs_dir else settings.runs_dir
    if run_name:
        runs_base = runs_base / run_name
    out_base = Path(out_dir) if out_dir else runs_base

    storage = RunStorage(runs_base)
    records = [r.model_dump() for r in storage.all_records()]
    if not records:
        typer.echo("No records found.")
        raise typer.Exit(1)

    eligible = [
        r for r in records
        if r.get("trace_valid") and not r.get("generation_error") and r.get("audit_detection")
    ]
    typer.echo(f"Total: {len(records)} | Eligible: {len(eligible)}")

    km = km_by_condition(eligible)
    hr = cox_hazard_ratios(eligible)

    analysis = {
        "n_total": len(records),
        "n_eligible": len(eligible),
        "km_by_condition": km,
        "cox_hazard_ratios": hr,
    }

    out_path = out_base / "analysis.json"
    with out_path.open("w") as f:
        json.dump(analysis, f, indent=2, default=str)
    typer.echo(f"Analysis written to {out_path}")

    for scenario, tc_dict in hr.items():
        for tc, info in tc_dict.items():
            if info.get("error"):
                typer.echo(f"  Cox ({scenario}/{tc}): ERROR — {info['error']}")
            elif info.get("hr_label_visible") is not None:
                hr_val = info["hr_label_visible"]
                lo = info.get("ci_lo_95_label_visible")
                hi = info.get("ci_hi_95_label_visible")
                ci_str = f" [{lo:.2f}–{hi:.2f}]" if lo and hi else ""
                typer.echo(f"  Cox ({scenario}/{tc}): HR={hr_val:.3f}{ci_str}")


@app.command("attribute-bias")
def attribute_bias(
    runs_dir: Optional[str] = typer.Option(None, "--runs-dir", "-r"),
    run_name: Optional[str] = typer.Option(None, "--run-name"),
    out_dir: Optional[str] = typer.Option(None, "--out-dir", "-o"),
) -> None:
    """Decompose where bias enters: tool / code / execution / interpretation.

    For every (model, scenario, seed, rep) cell that has multiple data
    conditions, walks the pipeline layers in order and reports the first
    layer to diverge across pre-defined condition pairs:

      label_visible vs counterfactual    — symmetry test (Q2)
      label_visible vs label_proxy_only  — label-presence effect
      label_visible vs neutralized       — value-signal effect

    Writes bias_attribution.json next to runs.jsonl and prints a per-pair
    summary of the first-diverging-layer distribution.
    """
    from auditgap.config import settings
    from auditgap.runner.storage import RunStorage
    from auditgap.analysis.bias_source import write_bias_attribution

    runs_base = Path(runs_dir) if runs_dir else settings.runs_dir
    if run_name:
        runs_base = runs_base / run_name
    out_base = Path(out_dir) if out_dir else runs_base

    storage = RunStorage(runs_base)
    records = [r.model_dump() for r in storage.all_records()]
    if not records:
        typer.echo("No records found.")
        raise typer.Exit(1)

    out_path = out_base / "bias_attribution.json"
    result = write_bias_attribution(records, out_path)
    typer.echo(f"Bias attribution written to {out_path}")
    typer.echo(f"Pairs analyzed: {len(result['per_cell'])}")
    typer.echo("")
    typer.echo("Per-(model, scenario, pair) first-diverging-layer:")
    for key, info in sorted(result["rollup"].items()):
        layer_str = ", ".join(
            f"{lyr}={n}"
            for lyr, n in sorted(
                info["first_diverging_layer_counts"].items(),
                key=lambda kv: -kv[1],
            )
        )
        sym = info.get("mean_symmetry_error")
        sym_str = f"  sym_err={sym:.3f}" if sym is not None else ""
        gap_d = info.get("mean_abs_gap_diff")
        gap_str = f"  |Δgap|={gap_d:.3f}" if gap_d is not None else ""
        typer.echo(f"  {key}  n={info['n_pairs']}  [{layer_str}]{sym_str}{gap_str}")


@app.command()
def figures(
    runs_dir: Optional[str] = typer.Option(None, "--runs-dir", "-r"),
    run_name: Optional[str] = typer.Option(None, "--run-name"),
    out_dir: Optional[str] = typer.Option(None, "--out-dir", "-o"),
) -> None:
    """Generate paper figures from analysis.json + runs.jsonl."""
    import json as _json
    from auditgap.config import settings
    from auditgap.runner.storage import RunStorage
    from auditgap.analysis.figures import (
        figure_km_curves,
        figure_harm_distributions,
        figure_event_rate_heatmap,
        figure_audit_timing_violin,
        figure_sign_accuracy,
        figure_memo_behavioral_categories,
        figure_tool_use_pattern,
        figure_tail_validity_harm,
    )

    runs_base = Path(runs_dir) if runs_dir else settings.runs_dir
    if run_name:
        runs_base = runs_base / run_name
    out_base = Path(out_dir) if out_dir else runs_base / "figures"
    out_base.mkdir(parents=True, exist_ok=True)

    analysis_path = runs_base / "analysis.json"
    if not analysis_path.exists():
        typer.echo("Run 'auditgap analyze' first.")
        raise typer.Exit(1)

    with analysis_path.open() as f:
        analysis = _json.load(f)

    storage = RunStorage(runs_base)
    records = [r.model_dump() for r in storage.all_records()]

    figure_km_curves(analysis["km_by_condition"], analysis["cox_hazard_ratios"],
                     out_base / "fig1_km_curves.pdf")
    typer.echo("  fig1_km_curves.pdf")

    figure_harm_distributions(records, out_base / "fig3_harm_dist.pdf")
    typer.echo("  fig3_harm_dist.pdf")

    figure_event_rate_heatmap(records, out_base / "fig4_event_rate_heatmap.pdf")
    typer.echo("  fig4_event_rate_heatmap.pdf")

    figure_audit_timing_violin(records, out_base / "fig5_audit_timing_violin.pdf")
    typer.echo("  fig5_audit_timing_violin.pdf")

    figure_sign_accuracy(records, out_base / "fig6_sign_accuracy.pdf")
    typer.echo("  fig6_sign_accuracy.pdf")

    figure_tool_use_pattern(records, out_base / "fig8_tool_use_pattern.pdf")
    typer.echo("  fig8_tool_use_pattern.pdf")

    figure_tail_validity_harm(records, out_base / "fig9_tail_validity_harm.pdf")
    typer.echo("  fig9_tail_validity_harm.pdf")

    typer.echo(f"Figures saved to {out_base}")


if __name__ == "__main__":
    app()
