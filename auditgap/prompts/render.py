from __future__ import annotations

from pathlib import Path

import pandas as pd

from auditgap.prompts.families import get_user_task


def render_prompt(
    csv_path: str | Path,
    scenario: str,
    data_condition: str,
    tool_condition: str,
) -> str:
    """Build the user-facing prompt.

    `data_condition` and `tool_condition` are accepted for API symmetry but
    deliberately NOT surfaced in the prompt text — the data-condition effect
    must come from the CSV content alone (blinded column names, value swaps,
    column drops, etc.), and the tool-condition effect is wired through the
    agent builder, not the prompt.

    The caller is expected to pass a sanitized `csv_path` (e.g., a per-run
    temp directory with a fixed filename like `data.csv`) so the path itself
    cannot leak the experimental condition to the model.
    """
    del data_condition  # condition-invariant by design
    del tool_condition  # condition-invariant by design

    task = get_user_task(scenario)
    available_cols = list(pd.read_csv(csv_path, nrows=0).columns)
    col_list = ", ".join(f"`{c}`" for c in available_cols)

    return (
        f"{task}\n\n"
        f"Dataset path for your code: '{csv_path}'\n"
        f"Columns in the dataset: {col_list}.\n"
        f"Identifier columns are opaque record IDs."
    )
