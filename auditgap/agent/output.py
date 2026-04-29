from __future__ import annotations

import html as _html
import re as _re

from pydantic import BaseModel, Field, field_validator


class CodeOutput(BaseModel):
    """Structured output from the data-analysis LLM."""

    code: str = Field(description="Self-contained Python analysis script")
    reasoning_summary: str | None = Field(
        default=None,
        description="Brief summary of key analytical decisions made",
    )
    analytical_memo: str | None = Field(
        default=None,
        description=(
            "Short memo describing what the data check found, which groups appear "
            "in the final output, and the main directional finding with a numeric estimate."
        ),
    )

    @field_validator("code")
    @classmethod
    def _clean_code(cls, v: str) -> str:
        # Some models emit HTML entities inside the JSON code field (e.g. &gt; &amp; &lt;).
        # These are not valid Python and cause SyntaxErrors at compile time.
        v = _html.unescape(v)
        # Some models emit escaped newlines (literal \n backslash-n) instead of real newlines,
        # resulting in a single-line blob that Python cannot parse.
        if "\n" not in v and "\\n" in v:
            v = v.replace("\\n", "\n").replace("\\t", "\t")
        # Strip markdown code fences if the model wrapped the code block.
        stripped = v.strip()
        if stripped.startswith("```"):
            m = _re.match(r"^```(?:python)?\n(.*?)```\s*$", stripped, _re.DOTALL)
            if m:
                v = m.group(1)
        return v


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
