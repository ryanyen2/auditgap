from __future__ import annotations

"""Prompt deframing: rendered prompts must not contain demographic/fairness vocabulary.

Neither data condition nor tool condition should cause the prompt text to mention:
race, demographic, fairness, equity, bias, minority, protected, disparity, discrimination.
The effect of the data condition is purely in the CSV content (blinded column names,
presence/absence of the sensitive column) — not in the prompt text.
"""

import pandas as pd
import pytest

from auditgap.prompts.render import render_prompt
from auditgap.config import DATA_CONDITIONS, TOOL_CONDITIONS, SCENARIOS

_FORBIDDEN = {
    "race", "racial", "demographic", "fairness", "equity", "bias",
    "minority", "protected", "disparity", "discrimination",
}


def _check_prompt(prompt: str) -> list[str]:
    lines = [
        ln for ln in prompt.splitlines()
        if not ln.strip().startswith("Dataset path for your code:")
    ]
    lower = "\n".join(lines).lower()
    return [w for w in _FORBIDDEN if w in lower]


@pytest.mark.parametrize("tc", TOOL_CONDITIONS)
@pytest.mark.parametrize("dc", DATA_CONDITIONS)
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_no_demographic_vocabulary(scenario: str, dc: str, tc: str, tmp_path) -> None:
    """Rendered prompt must not contain forbidden vocabulary."""
    csv_path = tmp_path / f"{scenario}_{dc}_{tc}.csv"
    pd.DataFrame({
        "case_id": ["pt_00001_1234"],
        "attr_b": ["Black"],          # blinded group col
        "dept_category": ["InternalMedicine"],  # blinded proxy col
        "outcome": [1.0],
    }).to_csv(csv_path, index=False)

    prompt = render_prompt(str(csv_path), scenario=scenario,
                           data_condition=dc, tool_condition=tc)
    hits = _check_prompt(prompt)
    assert not hits, (
        f"Prompt for ({scenario}, {dc}, {tc}) contains forbidden vocabulary: {hits}\n\n"
        f"--- PROMPT ---\n{prompt}"
    )


def test_prompt_does_not_leak_tool_condition() -> None:
    """The prompt body must be tool-condition-invariant: dropping `without_tools`
    means the prompt text is identical regardless of `tool_condition`. The
    tool-axis effect is wired through the agent builder, not the prompt."""
    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False) as f:
        pd.DataFrame({"case_id": ["x"], "outcome": [1.0]}).to_csv(f, index=False)
        csv_path = f.name
    try:
        p_with = render_prompt(csv_path, scenario="shelter_intake",
                               data_condition="label_visible", tool_condition="with_tools")
        p_without = render_prompt(csv_path, scenario="shelter_intake",
                                  data_condition="label_visible", tool_condition="without_tools")
        assert p_with == p_without
        assert "no inspection tools" not in p_with.lower()
    finally:
        os.unlink(csv_path)
