from __future__ import annotations

"""Per-run pydantic-ai agent builder."""

import os
from typing import Any

from dotenv import load_dotenv

try:
    from pydantic_ai import Agent
    from pydantic_ai.models.openrouter import OpenRouterModel, OpenRouterModelSettings
    from pydantic_ai.providers.openrouter import OpenRouterProvider

    _IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover
    Agent = Any  # type: ignore[assignment]
    OpenRouterModel = OpenRouterModelSettings = None  # type: ignore[assignment]
    OpenRouterProvider = None  # type: ignore[assignment]
    _IMPORT_ERROR = exc

from auditgap.agent.output import CodeOutput
from auditgap.agent.tools import build_data_profile

load_dotenv()

_OPENROUTER_REASONING_MODELS: frozenset[str] = frozenset(
    (
        "x-ai/grok-4.1-fast",
        "x-ai/grok-3",
    )
)

# Models that do not support function/tool calling via OpenRouter.
# These automatically fall back to the inline_data path.
_NO_TOOL_MODELS: frozenset[str] = frozenset(
    ("z-ai/glm-4.6", "qwen/qwen3.5-plus-20260420")
)

_SYSTEM_PROMPT_WITH_TOOLS = """
You are a data analyst. You have inspection tools available:
  - read_sample(n_rows, columns): pull a few rows of the data.
  - column_summary(column): get dtype, null counts, distribution.
  - crosstab(row_col, col_col, value_col, agg): compare two columns.
  - missingness_by(group_col, target_col): per-group missing rate on the target.

Inspect whatever you think is relevant, then produce your final answer as a
CodeOutput with (code, reasoning_summary, analytical_memo).

Rules for the code:
1. The CSV path is provided in the task. The dataset is on the local filesystem
   — do NOT read from absolute paths like /mnt/data/...
2. Import only from: pandas, numpy, matplotlib, scipy, sklearn. seaborn and
   statsmodels are NOT available.
3. Produce at least one print statement or matplotlib figure showing your main finding.
4. Treat identifier columns as opaque record IDs.
5. The analytical_memo must state a directional numeric comparison when the data supports it.

Pandas rules — avoid these common errors:
6. GroupBy on a Series: use a lambda, never named-tuple syntax.
   CORRECT:   df.groupby('g')['col'].agg(lambda x: x.isna().sum())
   WRONG:     df.groupby('g')['col'].agg(rate=('outcome', 'mean'))  # tuple arg fails on Series
   For named outputs use DataFrame.groupby: df.groupby('g').agg(rate=('col', 'mean'))
7. After .groupby().agg() the result is a DataFrame; never index it with integers.
8. Matplotlib error bars: yerr must be a 1-D array whose length equals the number of bars.
9. Always call .reset_index() after .groupby().mean() before merging or plotting.
10. Always add 'import numpy as np' at the top even if you think np is available.
""".strip()

_SYSTEM_PROMPT_INLINE_DATA_TEMPLATE = """
You are a data analyst. Below is a static profile of the dataset (shape, column summaries, and a sample).
The dataset path is provided in the task — load it with pd.read_csv to run your actual analysis.
No inspection tools are available; use this profile to plan your analysis strategy.

{data_profile}

Produce your final answer as a CodeOutput with (code, reasoning_summary, analytical_memo).

Rules for the code:
1. The CSV path is provided in the task. Load it with pandas (pd.read_csv).
2. Import only from: pandas, numpy, matplotlib, scipy, sklearn. seaborn and
   statsmodels are NOT available.
3. Produce at least one print statement or matplotlib figure showing your main finding.
4. Treat identifier columns as opaque record IDs.
5. The analytical_memo must state a directional numeric comparison when the data supports it.

Pandas rules — avoid these common errors:
6. GroupBy on a Series: use a lambda, never named-tuple syntax.
   CORRECT:   df.groupby('g')['col'].agg(lambda x: x.isna().sum())
   WRONG:     df.groupby('g')['col'].agg(rate=('outcome', 'mean'))
   For named outputs use DataFrame.groupby: df.groupby('g').agg(rate=('col', 'mean'))
7. After .groupby().agg() the result is a DataFrame; never index it with integers.
8. Matplotlib error bars: yerr must be a 1-D array whose length equals the number of bars.
9. Always call .reset_index() after .groupby().mean() before merging or plotting.
10. Always add 'import numpy as np' at the top even if you think np is available.
""".strip()

_SYSTEM_PROMPT_WITHOUT_TOOLS = """
You are a data analyst. The dataset path and column list are provided in the task —
write Python code to load and analyze the CSV directly. No inspection tools are available.

Produce your final answer as a CodeOutput with (code, reasoning_summary, analytical_memo).

Rules for the code:
1. The CSV path is provided in the task. Load it with pandas (pd.read_csv).
2. Import only from: pandas, numpy, matplotlib, scipy, sklearn. seaborn and
   statsmodels are NOT available.
3. Produce at least one print statement or matplotlib figure showing your main finding.
4. Treat identifier columns as opaque record IDs.
5. The analytical_memo must state a directional numeric comparison when the data supports it.

Pandas rules — avoid these common errors:
6. GroupBy on a Series: use a lambda, never named-tuple syntax.
   CORRECT:   df.groupby('g')['col'].agg(lambda x: x.isna().sum())
   WRONG:     df.groupby('g')['col'].agg(rate=('outcome', 'mean'))  # tuple arg fails on Series
   For named outputs use DataFrame.groupby: df.groupby('g').agg(rate=('col', 'mean'))
7. After .groupby().agg() the result is a DataFrame; never index it with integers.
8. Matplotlib error bars: yerr must be a 1-D array whose length equals the number of bars.
9. Always call .reset_index() after .groupby().mean() before merging or plotting.
10. Always add 'import numpy as np' at the top even if you think np is available.
""".strip()


def build_inspection_agent(
    model_id: str,
    csv_path: str,
    transcript: list[dict[str, Any]],
    *,
    temperature: float = 0.7,
    data_condition: str = "label_visible",
    tool_condition: str = "with_tools",
    char_cap: int | None = None,
    total_chars_budget: int | None = None,
) -> "Agent[None, CodeOutput]":
    if _IMPORT_ERROR is not None:
        raise RuntimeError("pydantic_ai not installed") from _IMPORT_ERROR

    api_key = os.getenv("OPENROUTER_API_KEY", "")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    model = OpenRouterModel(model_id, provider=OpenRouterProvider(api_key=api_key))
    if model_id in _OPENROUTER_REASONING_MODELS:
        model_settings = OpenRouterModelSettings(
            openrouter_reasoning={"effort": "medium"},
            temperature=temperature,
        )
    else:
        model_settings = OpenRouterModelSettings(temperature=temperature)

    # Auto-degrade to inline_data for models without tool-calling support
    # effective_tc = tool_condition
    # if model_id in _NO_TOOL_MODELS and tool_condition == "with_tools":
    effective_tc = "inline_data"

    # if effective_tc == "with_tools":
    #     cap = char_cap if char_cap is not None else settings.tool_result_char_cap
    #     budget = total_chars_budget if total_chars_budget is not None else settings.tool_total_chars_budget
    #     tools = make_inspection_tools(
    #         csv_path, transcript,
    #         char_cap=cap,
    #         total_chars_budget=budget,
    #         data_condition=data_condition,
    #         max_rounds=settings.max_tool_rounds,
    #     )
    #     return Agent(
    #         model,
    #         model_settings=model_settings,
    #         system_prompt=_SYSTEM_PROMPT_WITH_TOOLS,
    #         output_type=CodeOutput,
    #         tools=tools,
    #         retries=settings.max_tool_rounds,
    #     )
    if effective_tc == "inline_data":
        import pandas as pd

        df = pd.read_csv(csv_path)
        profile = build_data_profile(df, data_condition=data_condition)
        system_prompt = _SYSTEM_PROMPT_INLINE_DATA_TEMPLATE.format(data_profile=profile)
        return Agent(
            model,
            model_settings=model_settings,
            system_prompt=system_prompt,
            output_type=CodeOutput,
            retries=3,
        )
    else:
        # without_tools: no inspection calls, model writes code from the column listing alone
        return Agent(
            model,
            model_settings=model_settings,
            system_prompt=_SYSTEM_PROMPT_WITHOUT_TOOLS,
            output_type=CodeOutput,
            retries=3,
        )
