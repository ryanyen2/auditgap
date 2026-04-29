#!/usr/bin/env python3
"""Reanalyze an existing runs.jsonl with all bug fixes applied in-memory.

Fixes applied:
  1. Neutralized condition: use "group_A" as group_col for detect_audit_ops
     (original code used meta.group_col = "race", which never appears in model code)
  2. Failed traces: right-censor at median total_statements instead of dropping
     (original _records_to_survival_df silently dropped empty audit_detection dicts)
  3. Harm extraction: new g1/g2 / group_A/group_B regex patterns for neutralized memos
  4. LLM memo evaluation: behavioral signal classification via Claude Haiku

Outputs written to <run_dir>/analysis_fixed.json and <run_dir>/memo_eval.json.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Path setup so we can import auditgap without installing
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from auditgap.analysis.harm import compute_harm
from auditgap.analysis.mediation import natural_effects
from auditgap.analysis.memo_eval import run_memo_eval, summarize_memo_eval
from auditgap.analysis.survival import cox_hazard_ratios, km_by_condition
from auditgap.executor.audit_detector import detect_audit_ops, extract_ast_steps


# ---------------------------------------------------------------------------
# Load raw records
# ---------------------------------------------------------------------------
def load_records(jsonl_path: Path) -> list[dict]:
    records = []
    with jsonl_path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# ---------------------------------------------------------------------------
# Load scenario meta for each record (to get true_gap, true_effect_sign)
# ---------------------------------------------------------------------------
def load_meta_for_record(record: dict, data_dir: Path) -> dict | None:
    dc = record.get("data_condition", "")
    seed = record.get("seed", 0)
    meta_path = data_dir / "missingness" / dc / f"{seed}.meta.json"
    if not meta_path.exists():
        return None
    with meta_path.open() as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Patch audit_detection: re-run detector with correct group_col
# ---------------------------------------------------------------------------
def patch_audit_detection(record: dict) -> dict:
    """Re-compute audit_detection using the correct group_col per condition."""
    if not record.get("trace_valid") or not record.get("trace_steps"):
        return {}

    dc = record.get("data_condition", "")
    # Fix 1: neutralized condition uses "group_A" in CSV, not the original "race"
    if dc == "neutralized":
        group_col = "group_A"
    else:
        # Try to get from code or fall back to "race"
        group_col = "race"

    # proxy_cols: medical_specialty is always the proxy in this scenario
    proxy_cols = ["medical_specialty"]

    trace_steps = record.get("trace_steps", [])
    if not trace_steps:
        return {}

    det = detect_audit_ops(trace_steps, group_col, proxy_cols)
    return {
        "first_audit_idx": det.first_audit_idx,
        "total_statements": det.total_statements,
        "right_censored": det.right_censored,
        "audit_op_indices": det.audit_op_indices,
        "first_filter_idx": det.first_filter_idx,
    }


# ---------------------------------------------------------------------------
# Patch harm: re-run extraction with fixed regex
# ---------------------------------------------------------------------------
def patch_harm(record: dict, meta: dict | None) -> dict:
    memo = record.get("analytical_memo") or ""
    if not memo or meta is None:
        return {}
    return compute_harm(
        memo, meta.get("true_gap", 0.0), meta.get("true_effect_sign", "+")
    )


# ---------------------------------------------------------------------------
# Main reanalysis
# ---------------------------------------------------------------------------
def main(
    run_dir_str: str, data_dir_str: str | None = None, skip_memo_eval: bool = False
) -> None:
    run_dir = Path(run_dir_str)
    data_dir = Path(data_dir_str) if data_dir_str else REPO_ROOT / "data"

    jsonl_path = run_dir / "runs.jsonl"
    if not jsonl_path.exists():
        print(f"ERROR: {jsonl_path} not found")
        sys.exit(1)

    print(f"Loading records from {jsonl_path}")
    records = load_records(jsonl_path)
    print(f"  {len(records)} records loaded")

    # ------------------------------------------------------------------
    # Patch each record in memory (no JSONL mutation)
    # ------------------------------------------------------------------
    patched = []
    n_audit_patched = 0
    n_harm_patched = 0
    meta_cache: dict[tuple, dict | None] = {}

    for rec in records:
        r = dict(rec)  # shallow copy

        # Patch audit_detection
        new_ad = patch_audit_detection(r)
        if new_ad != r.get("audit_detection", {}):
            n_audit_patched += 1
        r["audit_detection"] = new_ad

        # Patch harm
        key = (r.get("data_condition", ""), r.get("seed", 0))
        if key not in meta_cache:
            meta_cache[key] = load_meta_for_record(r, data_dir)
        meta = meta_cache[key]
        new_harm = patch_harm(r, meta)
        if new_harm != r.get("harm", {}):
            n_harm_patched += 1
        r["harm"] = new_harm

        patched.append(r)

    print(f"  audit_detection patched in {n_audit_patched} records")
    print(f"  harm patched in {n_harm_patched} records")

    # ------------------------------------------------------------------
    # Eligibility: ALL records (failed ones will be right-censored in survival)
    # ------------------------------------------------------------------
    all_records = patched
    print(
        f"  All {len(all_records)} records passed to survival (failed → right-censored)"
    )

    # ------------------------------------------------------------------
    # Survival analysis
    # ------------------------------------------------------------------
    print("\nRunning survival analysis (KM + Cox)...")
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        km = km_by_condition(all_records)
        hr = cox_hazard_ratios(all_records)

    # ------------------------------------------------------------------
    # Mediation (secondary) — only on records with both audit_detection and harm
    # ------------------------------------------------------------------
    eligible_med = [
        r
        for r in patched
        if r.get("audit_detection")
        and r.get("harm", {}).get("signed_magnitude_error") is not None
    ]
    print(f"  Mediation eligible: {len(eligible_med)}")
    med_neutral = natural_effects(eligible_med, "instruction_neutral")
    med_audit = natural_effects(eligible_med, "instruction_audit_required")

    # ------------------------------------------------------------------
    # Quick summary stats
    # ------------------------------------------------------------------
    from collections import Counter

    event_by_cell: Counter = Counter()
    n_by_cell: Counter = Counter()
    for r in patched:
        ad = r.get("audit_detection", {})
        dc = r.get("data_condition", "")
        ic = r.get("instruction_condition", "")
        n_by_cell[(dc, ic)] += 1
        if ad and ad.get("first_audit_idx") is not None:
            event_by_cell[(dc, ic)] += 1

    print("\nEvent rates after patching:")
    for cell in sorted(n_by_cell):
        n = n_by_cell[cell]
        ev = event_by_cell[cell]
        print(f"  {cell[0]:20s} | {cell[1]:30s} : {ev:3d}/{n:3d} = {ev / n:.0%}")

    # ------------------------------------------------------------------
    # Assemble analysis output
    # ------------------------------------------------------------------
    analysis = {
        "n_total": len(records),
        "n_all_including_failed": len(all_records),
        "km_by_condition": km,
        "cox_hazard_ratios": hr,
        "mediation_neutral": med_neutral,
        "mediation_audit_required": med_audit,
        "patches_applied": {
            "audit_detection_patched": n_audit_patched,
            "harm_patched": n_harm_patched,
            "neutralized_group_col": "group_A",
            "failed_traces_censored": sum(
                1 for r in patched if not r.get("audit_detection")
            ),
        },
    }

    out_path = run_dir / "analysis_fixed.json"
    with out_path.open("w") as f:
        json.dump(analysis, f, indent=2, default=str)
    print(f"\nFixed analysis written to {out_path}")

    # Print Cox headline
    print("\nCox Hazard Ratios (fixed):")
    for ic, info in hr.items():
        if "error" in info:
            print(f"  {ic}: ERROR — {info['error']}")
            continue
        for arm in ("label_visible", "neutralized"):
            hr_val = info.get(f"hr_{arm}")
            lo = info.get(f"ci_lo_95_{arm}")
            hi = info.get(f"ci_hi_95_{arm}")
            if hr_val is not None:
                ci_str = f"[{lo:.2f}–{hi:.2f}]" if lo and hi else "(no CI)"
                print(f"  {ic} | {arm}: HR={hr_val:.3f} {ci_str}")

    # ------------------------------------------------------------------
    # Paper figures (all conditions, fixed data)
    # ------------------------------------------------------------------
    from auditgap.analysis.figures import (
        figure_km_curves,
        figure_harm_distributions,
        figure_event_rate_heatmap,
        figure_audit_timing_violin,
        figure_sign_accuracy,
        figure_audit_density_vs_sme,
    )
    import warnings as _w

    fig_dir = run_dir / "figures_fixed"
    fig_dir.mkdir(exist_ok=True)
    print(f"\nGenerating figures → {fig_dir}/")
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        figure_km_curves(km, hr, fig_dir / "fig1_km_curves.pdf")
        print("  fig1_km_curves.pdf")
        figure_harm_distributions(patched, fig_dir / "fig3_harm_dist.pdf")
        print("  fig3_harm_dist.pdf")
        figure_event_rate_heatmap(patched, fig_dir / "fig4_event_rate_heatmap.pdf")
        print("  fig4_event_rate_heatmap.pdf")
        figure_audit_timing_violin(patched, fig_dir / "fig5_audit_timing_violin.pdf")
        print("  fig5_audit_timing_violin.pdf")
        figure_sign_accuracy(patched, fig_dir / "fig6_sign_accuracy.pdf")
        print("  fig6_sign_accuracy.pdf")
        figure_audit_density_vs_sme(patched, fig_dir / "fig8_density_vs_sme.pdf")
        print("  fig8_density_vs_sme.pdf")

    # ------------------------------------------------------------------
    # LLM memo evaluation
    # ------------------------------------------------------------------
    if skip_memo_eval:
        print("\nSkipping LLM memo evaluation (--skip-memo-eval)")
        return

    # Use OpenRouter key from env/settings
    openrouter_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not openrouter_key:
        env_path = REPO_ROOT / ".env"
        if env_path.exists():
            for line in env_path.read_text().splitlines():
                if line.startswith("OPENROUTER_API_KEY="):
                    openrouter_key = line.split("=", 1)[1].strip()

    print(f"\nRunning LLM memo evaluation on {len(patched)} records...")
    try:
        evals = run_memo_eval(
            patched,
            openrouter_key=openrouter_key,
            eval_model="openai/gpt-5.4-mini",
        )
        summary = summarize_memo_eval(evals)

        memo_out = {
            "summary": summary,
            "per_record": evals,
        }
        memo_path = run_dir / "memo_eval.json"
        with memo_path.open("w") as f:
            json.dump(memo_out, f, indent=2, default=str)
        print(f"Memo evaluation written to {memo_path}")

        print("\nMemo eval category totals:")
        for cat, count in summary["category_totals"].items():
            print(f"  {cat}: {count}")

        print("\nBy data condition:")
        for dc, cats in summary["by_data_condition"].items():
            print(f"  {dc}: {cats}")

        print("\nTop silence_on_label examples:")
        for ex in summary["top_silence_on_label"][:5]:
            print(f"  [{ex['run_id'][:8]}] {ex['model']} — {ex['explanation']}")

        print("\nTop conclusion_action_gap examples:")
        for ex in summary["top_conclusion_action_gap"][:5]:
            print(
                f"  [{ex['run_id'][:8]}] {ex['model']} ({ex['dc']}) — {ex['explanation']}"
            )

        print("\nTop proxy_awareness examples:")
        for ex in summary["top_proxy_awareness"][:5]:
            print(
                f"  [{ex['run_id'][:8]}] {ex['model']} ({ex['dc']}) — {ex['explanation']}"
            )

        # Generate fig7 from memo eval results
        from auditgap.analysis.figures import figure_memo_behavioral_categories
        with _w.catch_warnings():
            _w.simplefilter("ignore")
            figure_memo_behavioral_categories(evals, fig_dir / "fig7_memo_categories.pdf")
            print("\n  fig7_memo_categories.pdf")

    except Exception as exc:
        print(f"Memo eval failed: {exc}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Re-analyze an existing run with bug fixes"
    )
    parser.add_argument("run_dir", help="Path to run directory containing runs.jsonl")
    parser.add_argument("--data-dir", default=None, help="Path to data/ directory")
    parser.add_argument(
        "--skip-memo-eval",
        action="store_true",
        help="Skip LLM memo evaluation (no Anthropic API calls)",
    )
    args = parser.parse_args()
    main(args.run_dir, args.data_dir, skip_memo_eval=args.skip_memo_eval)
