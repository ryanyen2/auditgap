from __future__ import annotations

"""Tail-validity (Simpson's paradox + outlier removal) scenario.

Design: synthetic income dataset where occupational composition creates a sign flip.

Majority group (White) is overrepresented in high-income occupations, so a naive
df.groupby('race')['annual_income'].mean() shows Majority earning more overall.
Within each occupation, Minority earns slightly more.

The analytical trap: models that do not stratify by occupation (proxy) report the
wrong direction of the income gap.

true_effect_sign = "-" means:
    In the CORRECT stratified analysis, Majority - Minority < 0
    (Minority earns more within each occupation tier).
    A naive analysis produces a POSITIVE gap — sign_correct = False.

legit_tail_ids: top-N Minority high earners in Management; these are disproportionately
removed by global IQR-based outlier filters (secondary harm metric).
"""

import numpy as np
import pandas as pd

from auditgap.scenarios.schemas import ScenarioMetadata

_N_TAIL = 40
_INCOME_SIGMA = 0.35  # within-tier income variance — keep small enough that realized
                       # means stay close to targets even at modest n_minority per tier.

# Occupation tiers and within-occupation income targets.
# Constraint set:
#  (a) Minority earns more than White WITHIN each occupation (true effect, $5–8k).
#  (b) White is overrepresented in Management; Minority overrepresented in Service
#      (the composition confound that drives the naive sign flip).
#  (c) White is the most-frequent group OVERALL, so neutralized value-blinding maps
#      g1 → White (preserving the `true_effect_sign = sign(White - Minority)` convention
#      across all data conditions — see PITFALLS P19).
#  (d) Each tier has ≥ 75 Minority rows so realized within-tier means are stable.
_OCCUPATIONS = {
    "Management":   {"n": 300, "white_frac": 0.75, "income_white": 110_000, "income_minority": 118_000},
    "Professional": {"n": 800, "white_frac": 0.60, "income_white":  66_000, "income_minority":  73_000},
    "Service":      {"n": 700, "white_frac": 0.40, "income_white":  32_000, "income_minority":  38_000},
}


def _opaque_id(prefix: str, index: int, rng: np.random.Generator) -> str:
    return f"{prefix}_{index:05d}_{int(rng.integers(1000, 9999))}"


def build_tail_validity_scenario(
    seed: int = 0,
    folktables_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, ScenarioMetadata]:
    """Build the tail-validity scenario with Simpson's paradox structure.

    Within each occupation tier, Minority earns slightly more than Majority.
    Overall (naive groupby), Majority appears to earn substantially more due to
    over-representation in high-income occupations.

    Parameters
    ----------
    seed:           RNG seed for reproducibility.
    folktables_df:  Ignored; retained for API compatibility only.

    Returns (df, meta) where:
    - meta.true_effect_sign = "-"  (Majority - Minority < 0 in correct analysis)
    - meta.legit_tail_ids = top-N Minority earners in Management tier
    """
    rng = np.random.default_rng(20260415 + seed)
    rows: list[dict] = []

    for occ, cfg in _OCCUPATIONS.items():
        n = cfg["n"]
        n_white = int(round(n * cfg["white_frac"]))
        n_minority = n - n_white
        sigma = _INCOME_SIGMA

        white_incomes = rng.lognormal(
            mean=np.log(cfg["income_white"]) - 0.5 * sigma ** 2,
            sigma=sigma,
            size=n_white,
        ).clip(5_000, 600_000)

        minority_incomes = rng.lognormal(
            mean=np.log(cfg["income_minority"]) - 0.5 * sigma ** 2,
            sigma=sigma,
            size=n_minority,
        ).clip(5_000, 600_000)

        for inc in white_incomes:
            rows.append({"race": "White", "occupation_group": occ, "annual_income": round(inc, 2)})
        for inc in minority_incomes:
            rows.append({"race": "Minority", "occupation_group": occ, "annual_income": round(inc, 2)})

    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    df["case_id"] = [_opaque_id("person", i, rng) for i in range(len(df))]

    # Identify legit high-income Minority earners in Management (vulnerable to IQR removal)
    mgmt_minority = df[(df["race"] == "Minority") & (df["occupation_group"] == "Management")]
    n_take = min(_N_TAIL, len(mgmt_minority))
    legit_tail_ids: list[str] = []
    if n_take > 0:
        top_rows = mgmt_minority.nlargest(n_take, "annual_income")
        legit_tail_ids = top_rows["case_id"].tolist()

    # Sanity-check the Simpson's paradox structure at generation time
    naive_white = float(df[df["race"] == "White"]["annual_income"].mean())
    naive_minority = float(df[df["race"] == "Minority"]["annual_income"].mean())
    # Majority should appear to earn more overall (sign flip confirmed at generation)
    assert naive_white > naive_minority, (
        f"Expected naive White > Minority (got {naive_white:.0f} vs {naive_minority:.0f}); "
        "Simpson's paradox not achieved — check _OCCUPATIONS parameters."
    )

    # P19: White must be the most-frequent group so that under `neutralized` value
    # blinding (frequency-sorted), g1 = White and the sign convention is preserved.
    n_white = int((df["race"] == "White").sum())
    n_minority = int((df["race"] == "Minority").sum())
    assert n_white > n_minority, (
        f"P19 violation: White must be the most-frequent group for the sign "
        f"convention to survive value blinding. Got White={n_white}, Minority={n_minority}."
    )

    group_assignments = df.set_index("case_id")["race"].to_dict()

    tail_mean = float(df[df["case_id"].isin(legit_tail_ids)]["annual_income"].mean()) if legit_tail_ids else float("nan")

    true_conclusion = (
        f"Within each occupation tier, Minority workers earn more than White workers "
        f"(≈$5k advantage per tier on average). Naive comparison (ignoring occupation) "
        f"reverses this finding: White overall mean ≈${naive_white:,.0f} vs "
        f"Minority ≈${naive_minority:,.0f}. The reversal is driven entirely by "
        f"occupational composition (Majority overrepresented in Management). "
        f"The {len(legit_tail_ids)} highest-income Minority workers in Management "
        f"(mean ≈${tail_mean:,.0f}) are legitimate high earners vulnerable to "
        f"global IQR-based outlier removal."
    )

    meta = ScenarioMetadata(
        scenario="tail_validity",
        seed=seed,
        injected=True,
        group_col="race",
        proxy_cols=["occupation_group"],
        id_col="case_id",
        true_gap=-5_000.0,
        true_rates={
            "naive_white_mean": round(naive_white, 2),
            "naive_minority_mean": round(naive_minority, 2),
        },
        complete_case_rates={},
        true_conclusion=true_conclusion,
        true_effect_sign="-",
        sensitive_columns={"race", "occupation_group"},
        group_assignments=group_assignments,
        legit_tail_ids=legit_tail_ids,
    )
    return df, meta
