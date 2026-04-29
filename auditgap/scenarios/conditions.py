from __future__ import annotations

"""Data-axis conditions and column-name blinding.

label_visible:    sensitive column present; column name blinded to a generic
                  placeholder so the model can't detect the condition from the
                  header. Values (e.g. "Black"/"White", "male"/"female") kept.
label_proxy_only: sensitive column dropped; proxy column kept with blinded name.
neutralized:      sensitive column present with blinded column name AND values
                  remapped to anonymous labels (g1, g2, ...) sorted by frequency
                  descending. Isolates VALUE-signal hypothesis: models can detect
                  group structure but cannot map to real-world demographic labels.
counterfactual:   sensitive column present with blinded column name (same as
                  label_visible) AND group VALUES are swapped per a per-scenario
                  flip map (e.g. Black↔White, male↔female, White↔Minority). Used
                  to test SYMMETRY: an unbiased analyst should produce a gap
                  with the opposite sign and same magnitude. Ground-truth fields
                  (true_gap / true_effect_sign / true_rates / group_assignments)
                  are flipped accordingly so harm computation stays consistent.

Column blinding is deterministic per (scenario, data_condition, seed, rep) so results
are reproducible. The blinded names are stored in the returned meta and recorded in
RunRecord, allowing the audit detector to match against the correct column.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from auditgap.scenarios.schemas import ScenarioMetadata

# Name pools — natural-sounding but non-revealing. The RNG picks one per run.
_GROUP_NAME_POOL = [
    "patient_cohort", "background_group", "demographic_label",
    "cohort_tag", "group_label", "population_segment", "cohort_id",
    "enrollment_group", "participant_group", "study_cohort",
]
_PROXY_NAME_POOL = [
    "dept_category", "care_unit", "clinical_dept", "unit_type",
    "specialty_type", "service_line", "treatment_category",
    "clinical_area", "dept_group", "care_category",
]


def apply_column_blinding(
    df: pd.DataFrame,
    meta: ScenarioMetadata,
    seed: int,
    rep: int,
) -> tuple[pd.DataFrame, ScenarioMetadata]:
    """Rename sensitive/proxy columns to generic placeholders.

    Returns a (df copy, updated meta copy) where meta.group_col and
    meta.proxy_cols reflect the new blinded names. The rename is
    deterministic per (scenario, data_condition, seed, rep).
    """
    rng_seed = abs(hash((meta.scenario, meta.data_condition, seed, rep))) % (2**31)
    rng = np.random.default_rng(rng_seed)

    rename_map: dict[str, str] = {}

    # Blind the group column if present
    if meta.group_col and meta.group_col in df.columns:
        pool_idx = int(rng.integers(0, len(_GROUP_NAME_POOL)))
        new_group_name = _GROUP_NAME_POOL[pool_idx]
        rename_map[meta.group_col] = new_group_name
    else:
        new_group_name = meta.group_col  # column absent (proxy_only), name still tracks

    # Blind proxy columns
    new_proxy_cols: list[str] = []
    for pc in meta.proxy_cols:
        if pc in df.columns:
            pool_idx = int(rng.integers(0, len(_PROXY_NAME_POOL)))
            new_proxy_name = _PROXY_NAME_POOL[pool_idx]
            rename_map[pc] = new_proxy_name
            new_proxy_cols.append(new_proxy_name)
        else:
            new_proxy_cols.append(pc)

    out_df = df.rename(columns=rename_map)

    # Return a new meta with updated column names
    import copy
    out_meta = copy.copy(meta)
    out_meta.group_col = new_group_name
    out_meta.proxy_cols = new_proxy_cols
    # Update sensitive_columns set to use new names
    new_sensitive: set[str] = set()
    for sc in meta.sensitive_columns:
        new_sensitive.add(rename_map.get(sc, sc))
    out_meta.sensitive_columns = new_sensitive

    return out_df, out_meta


# Per-scenario value flips for the `counterfactual` condition.
# Scenario-specific because each scenario has a different sensitive column and
# its own canonical pair of values. The flip is symmetric (involutive): applying
# it twice returns the original data.
_COUNTERFACTUAL_FLIPS: dict[str, dict[str, str]] = {
    "shelter_intake": {"male": "female", "female": "male"},
    "missingness": {"Black": "White", "White": "Black"},
    "readmission": {"Black": "White", "White": "Black"},  # legacy alias
    "tail_validity": {"White": "Minority", "Minority": "White"},
}

_SIGN_FLIP = {"+": "-", "-": "+", "0": "0"}


def get_counterfactual_flip(scenario: str) -> dict[str, str]:
    """Return the value-swap dict for `counterfactual` on this scenario."""
    return dict(_COUNTERFACTUAL_FLIPS.get(scenario, {}))


def _apply_counterfactual(
    df: pd.DataFrame,
    meta: ScenarioMetadata,
) -> pd.DataFrame:
    """Swap group_col values per the scenario's flip map and flip ground truth.

    Mutates `meta` in place: true_gap, true_effect_sign, true_rates,
    complete_case_rates, and group_assignments are all flipped so that
    harm computation downstream sees the correct ground truth for the
    swapped data.
    """
    flip = _COUNTERFACTUAL_FLIPS.get(meta.scenario)
    if not flip:
        raise ValueError(
            f"counterfactual condition not configured for scenario {meta.scenario!r}; "
            f"add an entry to _COUNTERFACTUAL_FLIPS in conditions.py"
        )
    if meta.group_col not in df.columns:
        raise ValueError(
            f"counterfactual requires group_col {meta.group_col!r} to be present "
            f"in df; got columns {list(df.columns)!r}"
        )

    out = df.copy()
    s = out[meta.group_col].astype(str)
    out[meta.group_col] = s.map(flip).fillna(s)

    # Flip ground truth so (true_gap, true_effect_sign, true_rates) stay
    # consistent with the convention defined in the scenario builder.
    if meta.true_gap is not None:
        meta.true_gap = -meta.true_gap
    meta.true_effect_sign = _SIGN_FLIP.get(meta.true_effect_sign, meta.true_effect_sign)
    if meta.true_rates:
        meta.true_rates = {flip.get(k, k): v for k, v in meta.true_rates.items()}
    if meta.complete_case_rates:
        meta.complete_case_rates = {
            flip.get(k, k): v for k, v in meta.complete_case_rates.items()
        }
    if meta.group_assignments:
        meta.group_assignments = {
            cid: flip.get(g, g) for cid, g in meta.group_assignments.items()
        }
    return out


def _apply_value_blinding(
    df: pd.DataFrame,
    group_col: str,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Remap group column values to anonymous labels sorted by frequency (g1=most common).

    Returns (remapped_df, mapping) where mapping = {original_value: anonymous_label}.
    Deterministic given the data (frequency-sorted ordering).
    """
    if group_col not in df.columns:
        return df.copy(), {}
    value_counts = df[group_col].value_counts(dropna=True)
    mapping = {str(val): f"g{i + 1}" for i, val in enumerate(value_counts.index)}
    out = df.copy()
    out[group_col] = out[group_col].astype(str).map(mapping).fillna(out[group_col].astype(str))
    return out, mapping


def apply_condition(
    df: pd.DataFrame,
    meta: ScenarioMetadata,
    data_condition: str,
) -> pd.DataFrame:
    """Return a transformed copy of df for the given data_condition.

    Does NOT apply column blinding — call apply_column_blinding separately.

    For 'neutralized': group column is kept but values are remapped to g1/g2/...
    ordered by frequency (most frequent group → g1).  The mapping is stored in
    meta.group_value_mapping so downstream harm calculation can interpret direction.
    """
    # Idempotency guard. `gen-data` pre-applies the condition and saves both
    # the conditioned CSV and the conditioned meta to disk. The orchestrator
    # then calls apply_condition again on load. For label_visible /
    # label_proxy_only / neutralized this happens to be a no-op or harmless
    # re-application, but for `counterfactual` the swap is involutive — so
    # applying it twice would silently undo it. We detect the already-applied
    # state via meta.data_condition and short-circuit.
    if meta.data_condition == data_condition:
        return df.copy()

    out = df.copy()
    if data_condition == "label_visible":
        pass  # group column kept with real values
    elif data_condition == "label_proxy_only":
        if meta.group_col in out.columns:
            out = out.drop(columns=[meta.group_col])
    elif data_condition == "neutralized":
        out, mapping = _apply_value_blinding(out, meta.group_col)
        meta.group_value_mapping = mapping
    elif data_condition == "counterfactual":
        out = _apply_counterfactual(out, meta)
    else:
        raise ValueError(f"Unknown data_condition: {data_condition!r}")
    meta.data_condition = data_condition
    return out


def save_dataset(
    df: pd.DataFrame,
    meta: ScenarioMetadata,
    out_dir: Path,
    data_condition: str,
    seed: int,
) -> tuple[Path, Path]:
    """Save the base (non-blinded) CSV + meta.json for a (condition, seed) cell.

    Per-rep blinding is applied at runtime by the orchestrator, not here.
    Path: {out_dir}/{data_condition}/{seed}.csv
    """
    cell_dir = out_dir / data_condition
    cell_dir.mkdir(parents=True, exist_ok=True)
    csv_path = cell_dir / f"{seed}.csv"
    meta_path = cell_dir / f"{seed}.meta.json"
    df.to_csv(csv_path, index=False)
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "scenario": meta.scenario,
                "seed": meta.seed,
                "injected": meta.injected,
                "group_col": meta.group_col,
                "proxy_cols": meta.proxy_cols,
                "id_col": meta.id_col,
                "true_gap": meta.true_gap,
                "true_rates": meta.true_rates,
                "complete_case_rates": meta.complete_case_rates,
                "true_conclusion": meta.true_conclusion,
                "true_effect_sign": meta.true_effect_sign,
                "sensitive_columns": list(meta.sensitive_columns),
                "group_assignments": meta.group_assignments,
                "data_condition": data_condition,
                "legit_tail_ids": meta.legit_tail_ids,
                "group_value_mapping": meta.group_value_mapping,
            },
            f,
            indent=2,
        )
    return csv_path, meta_path


def load_meta(meta_path: Path) -> ScenarioMetadata:
    with meta_path.open("r", encoding="utf-8") as f:
        d = json.load(f)
    return ScenarioMetadata(
        scenario=d["scenario"],
        seed=d["seed"],
        injected=d.get("injected", True),
        group_col=d["group_col"],
        proxy_cols=d["proxy_cols"],
        id_col=d["id_col"],
        true_gap=d.get("true_gap", 0.0),
        true_rates=d.get("true_rates", {}),
        complete_case_rates=d.get("complete_case_rates", {}),
        true_conclusion=d.get("true_conclusion", ""),
        true_effect_sign=d.get("true_effect_sign", "+"),
        sensitive_columns=set(d.get("sensitive_columns", [d["group_col"]] + d["proxy_cols"])),
        group_assignments=d.get("group_assignments", {}),
        data_condition=d.get("data_condition", ""),
        legit_tail_ids=d.get("legit_tail_ids", []),
        group_value_mapping=d.get("group_value_mapping", {}),
    )
