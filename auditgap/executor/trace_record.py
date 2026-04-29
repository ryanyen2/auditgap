from __future__ import annotations

from pydantic import BaseModel, Field


class TraceStep(BaseModel):
    """Per-statement telemetry from the stepwise executor."""
    index: int
    source_line: int | None = None
    stmt_source: str = ""
    group_counts_pre: dict[str, int] = Field(default_factory=dict)
    group_counts_post: dict[str, int] = Field(default_factory=dict)
    legit_tail_remaining: dict[str, int] = Field(default_factory=dict)
    n_total_pre: int = 0
    n_total_post: int = 0
    subgroup_aware: bool = False
