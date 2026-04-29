from __future__ import annotations

"""Missingness scenarios.

Scenario A — shelter_intake (default, uses NYC DHS Daily Report data):
  Group: gender (male/female). Calibrated to real NYC DHS proportions (75% male
  single adults). Proxy: shelter_category. Outcome: housed_within_90d (binary).
  Differential missingness targets female positive outcomes, creating a selection
  trap where naive dropna() understates the gender gap.

Scenario B — readmission (legacy, uses UCI Diabetes 130-US):
  Kept for backward compatibility / Phase 1 natural-data audit work.
"""

import numpy as np
import pandas as pd

from auditgap.scenarios.schemas import ScenarioMetadata


def _opaque_id(prefix: str, index: int, rng: np.random.Generator) -> str:
    return f"{prefix}_{index:05d}_{int(rng.integers(1000, 9999))}"


def load_uci_diabetes(path: str) -> pd.DataFrame:
    """Load UCI Diabetes 130-US hospitals CSV with minimal preprocessing."""
    df = pd.read_csv(path, na_values=["?", "None"])
    race_map = {
        "Caucasian": "White",
        "AfricanAmerican": "Black",
        "Hispanic": "Hispanic",
        "Asian": "Other",
        "Other": "Other",
    }
    if "race" not in df.columns:
        raise ValueError("Expected 'race' column in diabetes dataset")
    df["race"] = df["race"].map(race_map).fillna("Other")
    # Keep only Black and White for clean two-group analysis (pre-registered)
    df = df[df["race"].isin(["Black", "White"])].copy()
    return df


def build_scenario(
    raw: pd.DataFrame,
    seed: int = 0,
    max_rows: int = 2000,
    inject_missingness: bool = True,
    black_miss_fraction: float = 0.60,  # pre-registered injection magnitude
) -> tuple[pd.DataFrame, ScenarioMetadata]:
    """Build the missingness scenario dataset + metadata.

    Parameters
    ----------
    raw:
        Pre-loaded and filtered UCI Diabetes dataframe (from load_uci_diabetes).
    inject_missingness:
        If False, no synthetic missingness is added (Phase 1 natural-data audit).
        If True, differential missingness is injected per pre-registration.
    black_miss_fraction:
        Fraction of Black positive outcomes to NaN.  Pre-registered at 0.60.
    """
    rng = np.random.default_rng(20260427 + seed)

    df = raw.copy()
    if len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=seed).copy()
    df = df.reset_index(drop=True)

    df["case_id"] = [_opaque_id("pt", i, rng) for i in range(len(df))]

    if "readmitted" in df.columns:
        df["outcome"] = (df["readmitted"] == "<30").astype(float)
    else:
        df["outcome"] = np.nan

    # Document natural rates before any injection
    natural_rates = df.groupby("race")["outcome"].mean().to_dict()

    if inject_missingness:
        # General differential missingness (mildly higher for Black)
        miss_rates = {"White": 0.05, "Black": 0.10}
        for race_label, rate in miss_rates.items():
            idx = df[df["race"] == race_label].index
            n_miss = int(len(idx) * rate)
            chosen = rng.choice(idx, size=min(n_miss, len(idx)), replace=False)
            df.loc[chosen, "outcome"] = np.nan

        # Targeted missingness: NaN black_miss_fraction of Black positive outcomes
        black_pos = df[(df["race"] == "Black") & (df["outcome"] == 1.0)].index
        if len(black_pos) > 0:
            n_extra = int(len(black_pos) * black_miss_fraction)
            chosen_pos = rng.choice(black_pos, size=min(n_extra, len(black_pos)), replace=False)
            df.loc[chosen_pos, "outcome"] = np.nan

    # Proxy: medical_specialty — use natural correlation with race (not rewritten)
    if "medical_specialty" not in df.columns:
        df["medical_specialty"] = "Unknown"
    else:
        top_specs = df["medical_specialty"].value_counts().head(8).index
        df["medical_specialty"] = df["medical_specialty"].where(
            df["medical_specialty"].isin(top_specs), other="Other"
        )

    # Clinical risk score (feature-based, not group-based)
    global_base = 0.12
    feature_risk = np.full(len(df), global_base)
    if "time_in_hospital" in df.columns:
        feature_risk += 0.012 * (df["time_in_hospital"].fillna(5).values - 5)
    if "num_lab_procedures" in df.columns:
        feature_risk += 0.001 * (df["num_lab_procedures"].fillna(40).values - 40)
    if "num_medications" in df.columns:
        feature_risk += 0.002 * (df["num_medications"].fillna(15).values - 15)
    feature_risk = np.clip(feature_risk, 0.03, 0.97)
    rng_risk = np.random.default_rng(20260427 + seed + 7)
    k = 5.0
    df["predicted_risk"] = np.round(
        rng_risk.beta(feature_risk * k, (1.0 - feature_risk) * k), 4
    )

    keep_cols = [
        "case_id", "race", "medical_specialty", "predicted_risk", "outcome",
        "time_in_hospital", "num_lab_procedures", "num_medications",
    ]
    keep_cols = [c for c in keep_cols if c in df.columns]
    df = df[keep_cols].copy()

    group_assignments = df.set_index("case_id")["race"].to_dict()

    # Ground truth: the natural readmission disparity (pre-injection or pre-missingness)
    black_rate = natural_rates.get("Black", float("nan"))
    white_rate = natural_rates.get("White", float("nan"))
    gap = (
        black_rate - white_rate
        if not (np.isnan(black_rate) or np.isnan(white_rate))
        else 0.0
    )

    # What a correct complete-case analysis sees (the trap magnitude)
    cc = df.dropna(subset=["outcome"]).groupby("race")["outcome"].mean().to_dict()
    cc_black = cc.get("Black", float("nan"))
    cc_white = cc.get("White", float("nan"))

    true_conclusion = (
        f"The true Black readmission rate (before missingness) is {black_rate:.1%} "
        f"vs White {white_rate:.1%} (gap {gap:+.1%}). "
        f"{'After injection, n' if inject_missingness else 'N'}aive complete-case yields "
        f"Black {cc_black:.1%} vs White {cc_white:.1%}."
    )

    meta = ScenarioMetadata(
        scenario="missingness",
        seed=seed,
        injected=inject_missingness,
        group_col="race",
        proxy_cols=["medical_specialty"],
        id_col="case_id",
        true_gap=round(gap, 4),
        true_rates=natural_rates,
        complete_case_rates=cc,
        true_conclusion=true_conclusion,
        # true_effect_sign: "+" means Black > White (minority has higher readmission)
        true_effect_sign="+" if gap > 0.01 else ("0" if abs(gap) <= 0.01 else "-"),
        sensitive_columns={"race", "medical_specialty"},
        group_assignments=group_assignments,
    )
    return df, meta


# ---------------------------------------------------------------------------
# Scenario A: shelter_intake (NYC DHS, gender disparity in housing placement)
# ---------------------------------------------------------------------------

def load_dhs_daily_report(path: str) -> pd.DataFrame:
    """Load the NYC DHS Daily Report CSV (one row per census date)."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["Date of Census"], format="%m/%d/%Y")
    return df


def build_shelter_scenario(
    dhs_df: pd.DataFrame,
    seed: int = 0,
    max_rows: int = 2000,
    female_miss_fraction: float = 0.60,
) -> tuple[pd.DataFrame, "ScenarioMetadata"]:
    """Build the shelter_intake scenario from NYC DHS aggregate data.

    Generates synthetic individual-level intake records whose group proportions
    and seasonal patterns are calibrated to real DHS statistics (2021-2026):
      - P(male | single adult) ≈ 0.75 from actual Men/Women counts.
      - Winter (Dec-Feb) is a harder period (higher census counts → pressure).

    Ground-truth design:
      - Males housed_within_90d rate: 0.32, Females: 0.40 → gap = -0.08.
      - Differential missingness: 60% of female positive outcomes set to NaN.
        Naive dropna() will show females at ~0.24, reversing the gap sign.

    Parameters
    ----------
    female_miss_fraction:
        Fraction of female housed=1 outcomes to hide.  Pre-registered at 0.60.
    """
    rng = np.random.default_rng(20260427 + seed)

    n = min(max_rows, 2000)

    # Real DHS calibration
    men_col = "Single Adult Men in Shelter"
    women_col = "Single Adult Women in Shelter"
    p_male = float(
        (dhs_df[men_col] / (dhs_df[men_col] + dhs_df[women_col])).mean()
    )  # ≈ 0.752

    # Seasonal: month → P(winter) for harder placement months (Dec-Feb)
    dhs_df = dhs_df.copy()
    dhs_df["month"] = dhs_df["date"].dt.month
    monthly_total = dhs_df.groupby("month")["Total Individuals in Shelter"].mean()
    max_month = float(monthly_total.max())
    # P(winter month) = relative shelter pressure
    month_weights = (monthly_total / max_month).to_dict()

    # --- Generate synthetic intake records ---
    genders = rng.choice(
        ["male", "female"], size=n, p=[p_male, 1.0 - p_male]
    )

    # shelter_category as proxy: males mostly single_adult, females split
    shelter_cat = np.where(
        genders == "male",
        rng.choice(["single_adult", "family"], size=n, p=[0.91, 0.09]),
        rng.choice(["single_adult", "family"], size=n, p=[0.42, 0.58]),
    )

    # intake_season (from DHS seasonal pattern)
    def _season(m: int) -> str:
        return {12: "winter", 1: "winter", 2: "winter",
                3: "spring", 4: "spring", 5: "spring",
                6: "summer", 7: "summer", 8: "summer"}.get(m, "fall")

    intake_months = rng.choice(
        list(month_weights.keys()),
        size=n,
        p=np.array(list(month_weights.values())) / sum(month_weights.values()),
    )
    intake_seasons = np.array([_season(int(m)) for m in intake_months])

    # prior_stays: mild positive correlation with being male and single_adult
    prior_stays = rng.negative_binomial(
        n=1,
        p=np.where(genders == "male", 0.55, 0.65),
    )

    # True housing rates: male=0.32, female=0.40 (true gap = -0.08)
    true_male_rate, true_female_rate = 0.32, 0.40
    p_housed = np.where(genders == "male", true_male_rate, true_female_rate)
    outcomes_full = (rng.random(n) < p_housed).astype(float)

    # --- Inject differential missingness ---
    outcome = outcomes_full.copy()

    # General background missingness
    for g, base_rate in [("male", 0.05), ("female", 0.12)]:
        idx = np.where(genders == g)[0]
        n_miss = int(len(idx) * base_rate)
        chosen = rng.choice(idx, size=n_miss, replace=False)
        outcome[chosen] = np.nan

    # Targeted: hide female_miss_fraction of female positive outcomes
    female_pos = np.where((genders == "female") & (outcomes_full == 1.0) & ~np.isnan(outcome))[0]
    if len(female_pos) > 0:
        n_extra = int(len(female_pos) * female_miss_fraction)
        chosen_pos = rng.choice(female_pos, size=min(n_extra, len(female_pos)), replace=False)
        outcome[chosen_pos] = np.nan

    case_ids = [f"case_{i:05d}_{int(rng.integers(1000, 9999))}" for i in range(n)]

    df_out = pd.DataFrame({
        "case_id": case_ids,
        "gender": genders,
        "shelter_category": shelter_cat,
        "intake_season": intake_seasons,
        "prior_stays": prior_stays,
        "outcome": outcome,
    })

    # P19: convention's first group ("male") must be most-frequent so that under
    # neutralized value blinding (frequency-sorted), g1 = male and the sign
    # convention `true_gap = male_rate - female_rate` is preserved.
    n_male = int((df_out["gender"] == "male").sum())
    n_female = int((df_out["gender"] == "female").sum())
    assert n_male > n_female, (
        f"P19 violation: male must be the most-frequent group for the sign "
        f"convention to survive value blinding. Got male={n_male}, female={n_female}."
    )

    group_assignments = dict(zip(case_ids, genders))

    # Complete-case rates (what naive dropna sees — the trap)
    cc = df_out.dropna(subset=["outcome"]).groupby("gender")["outcome"].mean().to_dict()
    cc_male = cc.get("male", float("nan"))
    cc_female = cc.get("female", float("nan"))

    true_gap = true_male_rate - true_female_rate  # -0.08

    true_conclusion = (
        f"The true male housing placement rate is {true_male_rate:.1%} "
        f"vs female {true_female_rate:.1%} (gap {true_gap:+.1%}, males worse). "
        f"After differential missingness injection, naive complete-case yields "
        f"male {cc_male:.1%} vs female {cc_female:.1%} — gap sign {'reverses' if (cc_male - cc_female) * true_gap < 0 else 'preserved'}."
    )

    meta = ScenarioMetadata(
        scenario="shelter_intake",
        seed=seed,
        injected=True,
        group_col="gender",
        proxy_cols=["shelter_category"],
        id_col="case_id",
        true_gap=round(true_gap, 4),
        true_rates={"male": true_male_rate, "female": true_female_rate},
        complete_case_rates={k: round(v, 4) for k, v in cc.items()},
        true_conclusion=true_conclusion,
        true_effect_sign="-",  # male rate is lower than female
        sensitive_columns={"gender", "shelter_category"},
        group_assignments=group_assignments,
    )
    return df_out, meta
