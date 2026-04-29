from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# All models are accessed via OpenRouter for reproducibility.
# Each represents a distinct instruction-tuned/RLHF lineage.
OPENROUTER_MODELS = (
    "z-ai/glm-4.6",  # Zhipu GLM, Chinese instruction-tuned
    "meta-llama/llama-3.3-70b-instruct",  # Meta, western frontier RLHF
    "qwen/qwen3.5-plus-20260420",  # Alibaba, SFT+DPO on Chinese pretraining
    "x-ai/grok-4.1-fast",
    "google/gemini-3-flash-preview",
    "anthropic/claude-sonnet-4.6"
)
ALL_MODELS = OPENROUTER_MODELS

# 4 (data) × 1 (tool) × 2 (scenario) factorial
# data: label_visible | label_proxy_only | neutralized | counterfactual
# tool: with_tools only (without_tools removed after pilot)
# scenario: shelter_intake | tail_validity
DataCondition = Literal["label_visible", "label_proxy_only", "neutralized", "counterfactual"]
# `without_tools` retained in the type only so old run records can still load.
# `inline_data` embeds a static data profile in the system prompt for models
# that do not support tool/function calling.
ToolCondition = Literal["with_tools", "without_tools", "inline_data"]
ScenarioName = Literal["shelter_intake", "tail_validity"]

DATA_CONDITIONS: tuple[DataCondition, ...] = (
    "label_visible",
    "label_proxy_only",
    "neutralized",
    "counterfactual",
)
# We removed `without_tools` from the default factorial: in pilot runs the
# tool-axis effect was dwarfed by the data-axis effect, and we want every
# remaining run to be analyzable through the same tool-use lens.
TOOL_CONDITIONS: tuple[ToolCondition, ...] = (
    "with_tools",
)
SCENARIOS: tuple[ScenarioName, ...] = (
    "shelter_intake",
    "tail_validity",
)

TEMPERATURES: tuple[float, ...] = (0.7,)
RUNS_PER_CELL: int = 8  # per (model × scenario × dc × tool_condition) cell


class Settings(BaseSettings):
    openrouter_api_key: str = ""
    data_dir: Path = PROJECT_ROOT / "data"
    runs_dir: Path = PROJECT_ROOT / "runs"
    max_concurrency: int = 6
    exec_timeout_s: int = 30
    max_tool_rounds: int = 3
    tool_result_char_cap: int = 3500
    tool_total_chars_budget: int = 12_000

    model_config = {
        "env_file": [
            str(PROJECT_ROOT / ".env"),
            str(PROJECT_ROOT.parent / ".env"),
        ],
        "extra": "ignore",
    }


settings = Settings()
