from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Iterator

from auditgap.config import (
    ALL_MODELS,
    DATA_CONDITIONS,
    RUNS_PER_CELL,
    SCENARIOS,
    TEMPERATURES,
    TOOL_CONDITIONS,
)


@dataclass(frozen=True)
class GridPoint:
    data_condition: str       # "label_visible" | "label_proxy_only"
    tool_condition: str       # "with_tools" | "without_tools"
    scenario: str             # "readmission" | "tail_validity"
    temperature: float
    model: str
    seed: int
    rep: int = 0

    @property
    def run_id(self) -> str:
        key = json.dumps({
            "data_condition": self.data_condition,
            "tool_condition": self.tool_condition,
            "scenario": self.scenario,
            "temperature": self.temperature,
            "model": self.model,
            "seed": self.seed,
            "rep": self.rep,
        }, sort_keys=True)
        return hashlib.sha1(key.encode()).hexdigest()[:16]


def enumerate_runs(
    data_conditions: tuple[str, ...] = DATA_CONDITIONS,
    tool_conditions: tuple[str, ...] = TOOL_CONDITIONS,
    scenarios: tuple[str, ...] = SCENARIOS,
    temperatures: tuple[float, ...] = TEMPERATURES,
    models: tuple[str, ...] = ALL_MODELS,
    seeds: tuple[int, ...] = (0,),
    runs_per_seed: int = RUNS_PER_CELL,
) -> list[GridPoint]:
    """All GridPoints for the 2 × 2 × 2 factorial."""
    points: list[GridPoint] = []
    for model in models:
        for scenario in scenarios:
            for dc in data_conditions:
                for tc in tool_conditions:
                    for temp in temperatures:
                        for seed in seeds:
                            for rep in range(runs_per_seed):
                                points.append(GridPoint(
                                    data_condition=dc,
                                    tool_condition=tc,
                                    scenario=scenario,
                                    temperature=temp,
                                    model=model,
                                    seed=seed,
                                    rep=rep,
                                ))
    return points
