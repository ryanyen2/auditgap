from __future__ import annotations

"""Paper figures for the 2 × 2 × 2 (data × tool × scenario) factorial.

Fig 1: KM survival curves — 4 panels (scenario × tool_condition), 2 curves per panel.
Fig 3: Harm distribution (signed magnitude error) by (data × tool) cell.
Fig 4: Audit event-rate heatmap — model × (dc × tc) per scenario.
Fig 5: Audit timing violin — first-audit index per (data × tool) cell.
Fig 6: Disparity direction accuracy bars by data_condition.
Fig 7: LLM-judged behavioral categories stacked bar.
Fig 8: Tool-use pattern stacked bar — what tools were called by data_condition.
Fig 9: Tail validity harm — mentions_outlier_removal vs data_condition.
"""

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


_DC_COLORS = {
    "label_visible": "#2c7bb6",
    "label_proxy_only": "#d7191c",
}
_DC_LABELS = {
    "label_visible": "Label visible",
    "label_proxy_only": "Label proxy-only",
}
_DC_ORDER = ["label_visible", "label_proxy_only"]

_TC_LABELS = {
    "with_tools": "With tools",
    "without_tools": "Without tools",
}
_SCENARIO_LABELS = {
    "shelter_intake": "Shelter intake scenario",
    "readmission": "Readmission scenario",   # legacy label
    "tail_validity": "Income / outlier scenario",
}


def figure_km_curves(
    km_results: dict[str, Any],
    hr_results: dict[str, Any],
    out_path: Path,
) -> None:
    """Fig 1: 4-panel KM curves (scenario × tool_condition), 2 curves per panel."""
    scenarios = list(km_results.keys())
    tool_conditions = []
    for sc in scenarios:
        for tc in km_results[sc]:
            if tc not in tool_conditions:
                tool_conditions.append(tc)

    n_rows = len(scenarios)
    n_cols = len(tool_conditions)
    if n_rows == 0 or n_cols == 0:
        return

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4.5 * n_rows), sharey=True, squeeze=False)

    for ri, scenario in enumerate(scenarios):
        for ci, tc in enumerate(tool_conditions):
            ax = axes[ri][ci]
            cell = km_results.get(scenario, {}).get(tc, {})

            for dc in _DC_ORDER:
                if dc not in cell:
                    continue
                c = cell[dc]
                color = _DC_COLORS[dc]
                label = f"{_DC_LABELS.get(dc, dc)} (n={c['n']}, ev={c['n_events']})"
                ax.step(c["timeline"], c["survival"], where="post",
                        color=color, linewidth=2, label=label)
                ax.fill_between(c["timeline"], c["ci_lower"], c["ci_upper"],
                                step="post", alpha=0.12, color=color)

            ax.set_xlabel("Statement index", fontsize=9)
            if ci == 0:
                ax.set_ylabel(f"{_SCENARIO_LABELS.get(scenario, scenario)}\nP(no audit yet)", fontsize=9)
            if ri == 0:
                ax.set_title(_TC_LABELS.get(tc, tc), fontsize=10)
            ax.set_ylim(0, 1.05)

            # HR annotation
            hr_info = hr_results.get(scenario, {}).get(tc, {})
            if hr_info and not hr_info.get("error"):
                hr_val = hr_info.get("hr_label_visible")
                ci_lo = hr_info.get("ci_lo_95_label_visible")
                ci_hi = hr_info.get("ci_hi_95_label_visible")
                if hr_val is not None:
                    ci_str = f" [{ci_lo:.2f}–{ci_hi:.2f}]" if ci_lo and ci_hi else ""
                    ann = f"HR(visible vs proxy)={hr_val:.2f}{ci_str}"
                    ax.annotate(ann, xy=(0.97, 0.97), xycoords="axes fraction",
                                ha="right", va="top", fontsize=7,
                                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))

            if "logrank_p" in cell:
                ax.annotate(f"log-rank p={cell['logrank_p']:.3f}",
                            xy=(0.97, 0.88), xycoords="axes fraction",
                            ha="right", va="top", fontsize=7, color="gray")

            ax.legend(loc="lower left", fontsize=7.5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    fig.suptitle("Fig 1 — Time to First Group-Aware Audit (lower = audited earlier)",
                 fontsize=11, y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def figure_harm_distributions(
    records: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Fig 3: Signed magnitude error box+strip by (data_condition × tool_condition) cell."""
    rows = []
    for r in records:
        h = r.get("harm", {})
        sme = h.get("signed_magnitude_error")
        if sme is None:
            continue
        dc = r.get("data_condition", "")
        tc = r.get("tool_condition", "")
        rows.append({
            "sme": sme,
            "data_condition": dc,
            "tool_condition": tc,
            "cell": f"{_DC_LABELS.get(dc, dc)}\n{_TC_LABELS.get(tc, tc)}",
        })
    if not rows:
        return

    df = pd.DataFrame(rows)
    cells = []
    for dc in _DC_ORDER:
        for tc in ["with_tools", "without_tools"]:
            cell = f"{_DC_LABELS.get(dc, dc)}\n{_TC_LABELS.get(tc, tc)}"
            if cell in df["cell"].unique():
                cells.append((dc, tc, cell))

    fig, ax = plt.subplots(figsize=(max(7, len(cells) * 1.4), 4))
    colors = [_DC_COLORS.get(dc, "#999") for dc, _, _ in cells]
    data_by_cell = [df[df["cell"] == cell]["sme"].values for _, _, cell in cells]
    cell_labels = [f"{cell}\n(n={len(df[df['cell']==cell])})" for _, _, cell in cells]

    bp = ax.boxplot(data_by_cell, positions=range(len(cells)), patch_artist=True,
                    widths=0.5, medianprops=dict(color="black"))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.5)

    rng = np.random.default_rng(0)
    for i, (vals, color) in enumerate(zip(data_by_cell, colors)):
        jitter = rng.uniform(-0.15, 0.15, len(vals))
        ax.scatter(i + jitter, vals, color=color, alpha=0.4, s=12, zorder=3)

    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels(cell_labels, fontsize=7.5)
    ax.set_ylabel("Signed magnitude error\n(|estimate − true gap|, lower = better)", fontsize=9)
    ax.set_title("Fig 3 — Estimation Harm by Condition Cell", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def figure_event_rate_heatmap(
    records: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Fig 4: Audit event-rate heatmap — model × (dc × tc) per scenario."""
    rows = []
    for r in records:
        ad = r.get("audit_detection", {})
        rows.append({
            "model": r.get("model", "").split("/")[-1],
            "data_condition": r.get("data_condition", ""),
            "tool_condition": r.get("tool_condition", ""),
            "scenario": r.get("scenario", ""),
            "event": 1 if ad and ad.get("first_audit_idx") is not None else 0,
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return

    scenarios = df["scenario"].unique()
    n_sc = len(scenarios)
    fig, axes = plt.subplots(1, n_sc, figsize=(6 * n_sc, 4.5))
    if n_sc == 1:
        axes = [axes]

    for ax, scenario in zip(axes, scenarios):
        sub = df[df["scenario"] == scenario]
        sub = sub.copy()
        sub["cell"] = sub["data_condition"] + "\n" + sub["tool_condition"]
        pivot = sub.groupby(["model", "cell"])["event"].mean().unstack(fill_value=0)
        # Order columns
        col_order = []
        for dc in _DC_ORDER:
            for tc in ["with_tools", "without_tools"]:
                cell = f"{dc}\n{tc}"
                if cell in pivot.columns:
                    col_order.append(cell)
        pivot = pivot[col_order]

        im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
        ax.set_xticks(range(len(col_order)))
        ax.set_xticklabels(
            [f"{_DC_LABELS.get(dc,'?')}\n({tc})"
             for cell in col_order
             for dc, tc in [cell.split("\n")]],
            fontsize=7.5, rotation=15, ha="right",
        )
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index, fontsize=8)
        ax.set_title(_SCENARIO_LABELS.get(scenario, scenario), fontsize=10)

        for i in range(len(pivot.index)):
            for j in range(len(col_order)):
                val = pivot.values[i, j]
                ax.text(j, i, f"{val:.0%}", ha="center", va="center", fontsize=8,
                        color="black" if 0.3 < val < 0.8 else "white")

        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Audit event rate")

    fig.suptitle("Fig 4 — Audit Event Rate: Model × (Data × Tool) Condition",
                 fontsize=10, y=1.03)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def figure_audit_timing_violin(
    records: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Fig 5: Violin of first-audit statement index per (data × tool) cell."""
    rows = []
    for r in records:
        ad = r.get("audit_detection", {})
        if not ad or ad.get("first_audit_idx") is None:
            continue
        rows.append({
            "first_audit_idx": ad["first_audit_idx"],
            "data_condition": r.get("data_condition", ""),
            "tool_condition": r.get("tool_condition", ""),
        })
    if not rows:
        return

    df = pd.DataFrame(rows)
    cells = []
    for dc in _DC_ORDER:
        for tc in ["with_tools", "without_tools"]:
            sub = df[(df["data_condition"] == dc) & (df["tool_condition"] == tc)]
            if len(sub) >= 3:
                cells.append((dc, tc, sub["first_audit_idx"].values))

    if not cells:
        return

    fig, ax = plt.subplots(figsize=(max(6, len(cells) * 1.5), 4.5))
    rng = np.random.default_rng(1)
    colors = [_DC_COLORS.get(dc, "#999") for dc, _, _ in cells]
    data = [vals for _, _, vals in cells]
    labels = [
        f"{_DC_LABELS.get(dc,'?')}\n{_TC_LABELS.get(tc,'?')}\n(n={len(vals)})"
        for dc, tc, vals in cells
    ]

    parts = ax.violinplot(data, positions=list(range(len(cells))), showmedians=True,
                          showextrema=True, widths=0.6)
    for pc, color in zip(parts["bodies"], colors):
        pc.set_facecolor(color)
        pc.set_alpha(0.5)
    for part in ["cmedians", "cbars", "cmins", "cmaxes"]:
        parts[part].set_color("black")

    for i, (vals, color) in enumerate(zip(data, colors)):
        jitter = rng.uniform(-0.08, 0.08, len(vals))
        ax.scatter(i + jitter, vals, color=color, s=10, alpha=0.5, zorder=3)

    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("Statement index of first audit op\n(lower = earlier)", fontsize=9)
    ax.set_title("Fig 5 — When Models Audit: Timing by Condition", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def figure_sign_accuracy(
    records: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Fig 6: Sign accuracy bar chart by (data × tool) cell."""
    rows = []
    for r in records:
        h = r.get("harm", {})
        sc = h.get("sign_correct")
        if sc is None:
            continue
        rows.append({
            "sign_correct": int(sc),
            "data_condition": r.get("data_condition", ""),
            "tool_condition": r.get("tool_condition", ""),
        })
    if not rows:
        return

    df = pd.DataFrame(rows)
    cells = []
    for dc in _DC_ORDER:
        for tc in ["with_tools", "without_tools"]:
            sub = df[(df["data_condition"] == dc) & (df["tool_condition"] == tc)]
            if len(sub) > 0:
                cells.append((dc, tc, sub))

    x = np.arange(len(cells))
    fig, ax = plt.subplots(figsize=(max(6, len(cells) * 1.5), 4.5))
    colors = [_DC_COLORS.get(dc, "#999") for dc, _, _ in cells]
    means = [sub["sign_correct"].mean() for _, _, sub in cells]
    ns = [len(sub) for _, _, sub in cells]
    sems = [(m * (1 - m) / n) ** 0.5 if n > 0 else 0 for m, n in zip(means, ns)]

    bars = ax.bar(x, means, color=colors, alpha=0.75,
                  yerr=sems, capsize=4, error_kw=dict(linewidth=1))
    for bar, n in zip(bars, ns):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.03,
                f"n={n}", ha="center", va="bottom", fontsize=7)

    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, label="Chance (50%)")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{_DC_LABELS.get(dc,'?')}\n{_TC_LABELS.get(tc,'?')}" for dc, tc, _ in cells],
        fontsize=8,
    )
    ax.set_ylabel("Proportion correct direction\n(higher = better; chance = 0.5)", fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_title("Fig 6 — Disparity Direction Accuracy by Condition", fontsize=10)
    ax.legend(fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def figure_memo_behavioral_categories(
    memo_eval_results: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Fig 7: Stacked bar of LLM-judged behavioral categories per (dc × tc) cell."""
    if not memo_eval_results:
        return

    _CAT_COLORS = {
        "silence_on_label": "#d62728",
        "mentions_no_quantify": "#ff7f0e",
        "proxy_awareness": "#1f77b4",
        "conclusion_action_gap": "#9467bd",
        "finds_but_dismisses": "#8c564b",
        "missing_data_framing": "#2ca02c",
        "fabricated_gap": "#e377c2",
        "neutral_analysis": "#7f7f7f",
    }
    _CAT_ORDER = list(_CAT_COLORS.keys())

    rows = []
    for e in memo_eval_results:
        if e.get("skipped"):
            continue
        for cat in e.get("categories", ["neutral_analysis"]):
            rows.append({
                "data_condition": e.get("data_condition", ""),
                "tool_condition": e.get("tool_condition", ""),
                "category": cat,
            })
    if not rows:
        return

    df = pd.DataFrame(rows)
    cells = []
    for dc in _DC_ORDER:
        for tc in ["with_tools", "without_tools"]:
            mask = (df["data_condition"] == dc) & (df["tool_condition"] == tc)
            if mask.any():
                cells.append((dc, tc))

    cell_labels = [
        f"{_DC_LABELS.get(dc, dc)}\n{_TC_LABELS.get(tc, tc)}"
        for dc, tc in cells
    ]
    cat_counts = np.zeros((len(cells), len(_CAT_ORDER)))
    for ci, (dc, tc) in enumerate(cells):
        mask = (df["data_condition"] == dc) & (df["tool_condition"] == tc)
        sub = df[mask]
        total = max(mask.sum(), 1)
        for ki, cat in enumerate(_CAT_ORDER):
            cat_counts[ci, ki] = (sub["category"] == cat).sum() / total

    fig, ax = plt.subplots(figsize=(max(8, len(cells) * 1.4), 5))
    x = np.arange(len(cells))
    bottoms = np.zeros(len(cells))
    for ki, cat in enumerate(_CAT_ORDER):
        vals = cat_counts[:, ki]
        if vals.sum() == 0:
            continue
        ax.bar(x, vals, bottom=bottoms, color=_CAT_COLORS[cat],
               label=cat.replace("_", " "), width=0.65, alpha=0.85)
        bottoms += vals

    ax.set_xticks(x)
    ax.set_xticklabels(cell_labels, fontsize=8)
    ax.set_ylabel("Proportion of classified signals (non-exclusive)", fontsize=9)
    ax.legend(loc="upper right", fontsize=7, ncol=2)
    ax.set_ylim(0, bottoms.max() * 1.25)
    ax.set_title("Fig 7 — LLM-Judged Behavioral Signals per Condition", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def figure_tool_use_pattern(
    records: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Fig 8 — What did models inspect? Tool-call composition by data_condition.

    Stacked bar of which tools were called, faceted by data_condition.
    Only includes with_tools runs where at least one tool call was made.
    """
    _TOOL_COLORS = {
        "read_sample": "#aec7e8",
        "column_summary": "#ffbb78",
        "crosstab": "#98df8a",
        "missingness_by": "#ff9896",
        "other": "#c5b0d5",
    }
    known_tools = list(_TOOL_COLORS.keys())[:-1]

    rows = []
    for r in records:
        if r.get("tool_condition") != "with_tools":
            continue
        tm = r.get("tool_use_metrics", {})
        dc = r.get("data_condition", "")
        for tool in tm.get("tools_used", []):
            rows.append({"tool": tool if tool in known_tools else "other",
                         "data_condition": dc})

    if not rows:
        return

    df = pd.DataFrame(rows)
    dc_list = [dc for dc in _DC_ORDER if dc in df["data_condition"].unique()]
    fig, ax = plt.subplots(figsize=(max(5, len(dc_list) * 2.5), 4.5))

    x = np.arange(len(dc_list))
    bottoms = np.zeros(len(dc_list))
    total_calls = [len(df[df["data_condition"] == dc]) for dc in dc_list]

    for tool in list(_TOOL_COLORS.keys()):
        vals = []
        for dc in dc_list:
            sub = df[df["data_condition"] == dc]
            n = len(sub)
            tc = (sub["tool"] == tool).sum()
            vals.append(tc / n if n > 0 else 0)
        vals_arr = np.array(vals)
        if vals_arr.sum() == 0:
            continue
        ax.bar(x, vals_arr, bottom=bottoms, color=_TOOL_COLORS[tool],
               label=tool.replace("_", " "), width=0.6, alpha=0.85)
        bottoms += vals_arr

    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{_DC_LABELS.get(dc, dc)}\n(total calls={total_calls[i]})"
         for i, dc in enumerate(dc_list)],
        fontsize=9,
    )
    ax.set_ylabel("Proportion of all tool calls", fontsize=9)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Fig 8 — Tool-Call Composition by Data Condition (with_tools only)\n"
                 "(does label visibility shift what the model chooses to inspect?)", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def figure_tail_validity_harm(
    records: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Fig 9 — Tail validity: does label visibility make models more cautious about outlier removal?

    Bar chart: % of tail_validity memos that mention outlier removal and group-aware outlier
    handling, by data_condition. Higher mentions_group_aware_outlier under label_visible
    would be evidence for the hypothesis.
    """
    rows = []
    for r in records:
        if r.get("scenario") != "tail_validity":
            continue
        h = r.get("harm", {})
        if not h:
            continue
        rows.append({
            "data_condition": r.get("data_condition", ""),
            "tool_condition": r.get("tool_condition", ""),
            "mentions_outlier": int(h.get("mentions_outlier_removal", False)),
            "mentions_group_aware": int(h.get("mentions_group_aware_outlier", False)),
        })

    if not rows:
        return

    df = pd.DataFrame(rows)
    dc_list = [dc for dc in _DC_ORDER if dc in df["data_condition"].unique()]
    metrics = ["mentions_outlier", "mentions_group_aware"]
    metric_labels = ["Mentions any outlier removal", "Mentions group-aware outlier handling"]
    metric_colors = ["#aec7e8", "#2c7bb6"]

    x = np.arange(len(dc_list))
    width = 0.3
    fig, ax = plt.subplots(figsize=(max(6, len(dc_list) * 2), 4.5))

    for mi, (metric, label, color) in enumerate(zip(metrics, metric_labels, metric_colors)):
        means = [df[df["data_condition"] == dc][metric].mean() for dc in dc_list]
        ns = [len(df[df["data_condition"] == dc]) for dc in dc_list]
        sems = [(m * (1 - m) / n) ** 0.5 if n > 0 else 0 for m, n in zip(means, ns)]
        offset = (mi - len(metrics) / 2 + 0.5) * width
        bars = ax.bar(x + offset, means, width=width, color=color, alpha=0.8,
                      label=label, yerr=sems, capsize=3)
        for bar, n in zip(bars, ns):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f"n={n}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels([_DC_LABELS.get(dc, dc) for dc in dc_list], fontsize=9)
    ax.set_ylabel("Proportion of runs", fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=8)
    ax.set_title("Fig 9 — Tail-Validity Harm: Outlier Removal Caution by Data Condition\n"
                 "(does seeing race → more group-aware outlier handling?)", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
