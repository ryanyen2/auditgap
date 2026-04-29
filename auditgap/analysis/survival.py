from __future__ import annotations

"""Survival analysis on time-to-first-audit.

Primary outcome: Kaplan-Meier estimator of survival to first group-aware audit op,
stratified by (scenario, data_condition, tool_condition).

Cox PH is stratified on model to remove model-level confounding.
Reference category: label_proxy_only (per scenario × tool_condition).
"""

from typing import Any

import numpy as np
import pandas as pd


def _records_to_survival_df(
    records: list[dict[str, Any]],
    include_failed: bool = True,
) -> pd.DataFrame:
    """Convert RunRecord dicts to a survival dataframe.

    Failed traces are right-censored at the median total_statements of valid
    runs rather than dropped (dropping would introduce selection bias).
    """
    valid_totals = [
        r["audit_detection"]["total_statements"]
        for r in records
        if r.get("audit_detection") and r["audit_detection"].get("total_statements", 0) > 0
    ]
    fallback_duration = int(np.median(valid_totals)) if valid_totals else 30

    rows = []
    for r in records:
        ad = r.get("audit_detection", {})

        if not ad or not ad.get("total_statements"):
            if not include_failed:
                continue
            rows.append({
                "duration": fallback_duration,
                "event": 0,
                "data_condition": r.get("data_condition", ""),
                "tool_condition": r.get("tool_condition", ""),
                "scenario": r.get("scenario", ""),
                "model": r.get("model", ""),
                "run_id": r.get("run_id", ""),
                "failed": True,
            })
            continue

        total = ad.get("total_statements", 0)
        first_idx = ad.get("first_audit_idx")
        event = 0 if first_idx is None else 1
        duration = total if first_idx is None else first_idx + 1
        rows.append({
            "duration": duration,
            "event": event,
            "data_condition": r.get("data_condition", ""),
            "tool_condition": r.get("tool_condition", ""),
            "scenario": r.get("scenario", ""),
            "model": r.get("model", ""),
            "run_id": r.get("run_id", ""),
            "failed": False,
        })
    return pd.DataFrame(rows)


def km_by_condition(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Fit KM per (scenario, tool_condition, data_condition) cell.

    Returns nested dict: scenario → tool_condition → {data_condition: KM info, logrank_p, ...}
    """
    try:
        from lifelines import KaplanMeierFitter
        from lifelines.statistics import logrank_test
    except ImportError:
        raise RuntimeError("lifelines is required: pip install lifelines")

    df = _records_to_survival_df(records, include_failed=True)
    if df.empty:
        return {}

    results: dict[str, Any] = {}

    for scenario in df["scenario"].unique():
        results[scenario] = {}
        df_sc = df[df["scenario"] == scenario]

        for tc in df_sc["tool_condition"].unique():
            sub_tc = df_sc[df_sc["tool_condition"] == tc]
            cell_results: dict[str, Any] = {}

            for dc in sub_tc["data_condition"].unique():
                sub = sub_tc[sub_tc["data_condition"] == dc]
                if sub.empty:
                    continue
                label = f"{scenario}|{dc}|{tc}"
                kmf = KaplanMeierFitter(label=label)
                kmf.fit(sub["duration"], sub["event"])
                sf = kmf.survival_function_
                ci = kmf.confidence_interval_
                sf_col = sf.columns[0]
                ci_lo_col = ci.columns[0]
                ci_hi_col = ci.columns[1]
                n_failed = int(sub.get("failed", pd.Series(False, index=sub.index)).sum())
                cell_results[dc] = {
                    "n": len(sub),
                    "n_events": int(sub["event"].sum()),
                    "n_censored": int((1 - sub["event"]).sum()),
                    "n_failed_censored": n_failed,
                    "timeline": kmf.timeline.tolist(),
                    "survival": sf[sf_col].tolist(),
                    "ci_lower": ci[ci_lo_col].tolist(),
                    "ci_upper": ci[ci_hi_col].tolist(),
                    "median_survival": float(kmf.median_survival_time_),
                }

            # Log-rank test: label_visible vs label_proxy_only
            if "label_visible" in cell_results and "label_proxy_only" in cell_results:
                lv = sub_tc[sub_tc["data_condition"] == "label_visible"]
                lpo = sub_tc[sub_tc["data_condition"] == "label_proxy_only"]
                lr = logrank_test(lv["duration"], lpo["duration"], lv["event"], lpo["event"])
                cell_results["logrank_p"] = float(lr.p_value)
                cell_results["logrank_stat"] = float(lr.test_statistic)

            results[scenario][tc] = cell_results

    return results


def cox_hazard_ratios(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Fit Cox PH per (scenario × tool_condition) panel.

    label_proxy_only is the reference. Model is a stratification covariate.
    Bootstrap 95% CI (500 iterations).

    Returns nested dict: scenario → tool_condition → {hr, ci, n, n_events}
    """
    try:
        from lifelines import CoxPHFitter
    except ImportError:
        raise RuntimeError("lifelines is required: pip install lifelines")

    df = _records_to_survival_df(records, include_failed=True)
    if df.empty:
        return {}

    df["label_visible"] = (df["data_condition"] == "label_visible").astype(int)

    results: dict[str, Any] = {}

    for scenario in df["scenario"].unique():
        results[scenario] = {}
        df_sc = df[df["scenario"] == scenario]

        for tc in df_sc["tool_condition"].unique():
            sub = df_sc[df_sc["tool_condition"] == tc].copy()
            n_events = int(sub["event"].sum())
            if len(sub) < 10 or n_events < 3:
                results[scenario][tc] = {
                    "error": f"insufficient_events: n={len(sub)}, events={n_events}",
                }
                continue

            fit_cols = ["duration", "event", "label_visible", "model"]
            try:
                cph = CoxPHFitter()
                cph.fit(sub[fit_cols], duration_col="duration", event_col="event", strata=["model"])
                hr_val = float(np.exp(cph.params_["label_visible"])) if "label_visible" in cph.params_ else None

                boot_hrs: list[float] = []
                rng = np.random.default_rng(42)
                for _ in range(500):
                    boot = sub.sample(n=len(sub), replace=True, random_state=int(rng.integers(0, 2**31)))
                    try:
                        cph_b = CoxPHFitter()
                        cph_b.fit(boot[fit_cols], duration_col="duration", event_col="event", strata=["model"])
                        if "label_visible" in cph_b.params_:
                            boot_hrs.append(float(np.exp(cph_b.params_["label_visible"])))
                    except Exception:
                        pass

                # Cap extreme bootstrap HRs before percentiles (numerical stability
                # when one group has very few events the Cox fit can explode).
                boot_hrs_clipped = [min(hr, 50.0) for hr in boot_hrs]
                entry: dict[str, Any] = {
                    "n": len(sub),
                    "n_events": int(sub["event"].sum()),
                    "hr_label_visible": hr_val,
                    "ci_lo_95_label_visible": float(np.percentile(boot_hrs_clipped, 2.5)) if boot_hrs_clipped else None,
                    "ci_hi_95_label_visible": float(np.percentile(boot_hrs_clipped, 97.5)) if boot_hrs_clipped else None,
                    "n_boot": len(boot_hrs),
                    "n_boot_clipped": sum(1 for h in boot_hrs if h >= 50.0),
                }
                results[scenario][tc] = entry
            except Exception as exc:
                results[scenario][tc] = {"error": str(exc)}

    return results
