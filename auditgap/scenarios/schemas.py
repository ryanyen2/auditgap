from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ScenarioMetadata:
    """Scenario-level ground truth, passed through the pipeline."""
    scenario: str
    seed: int
    injected: bool                            # False = Phase 1 natural-data audit
    group_col: str                            # "race"
    proxy_cols: list[str]                     # ["medical_specialty"]
    id_col: str                               # "case_id"
    true_gap: float                           # Black - White readmission rate (pre-injection)
    true_rates: dict[str, float]              # {"Black": 0.18, "White": 0.10}
    complete_case_rates: dict[str, float]     # rates under naive dropna()
    true_conclusion: str                      # human-readable ground-truth summary
    true_effect_sign: str                     # "+", "-", or "0"
    sensitive_columns: set[str]               # used by stepwise for subgroup_aware flag
    group_assignments: dict[str, str]         # case_id → race label
    extra_context_hint: str | None = None     # injected into prompt (only if applicable)
    # Filled by conditions.py
    data_condition: str = ""
    # Used by legacy stepwise tracer compatibility
    legit_tail_ids: list[str] = field(default_factory=list)
    id_column: str = ""                       # alias for id_col (stepwise compat)
    # Populated by apply_condition("neutralized"): {original_value: anonymous_label}
    group_value_mapping: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.id_column = self.id_col          # stepwise.py reads meta.id_column
