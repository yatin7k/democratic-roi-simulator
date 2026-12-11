from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd

from simulation import DistributionSpec


DATA_DIR = Path(__file__).parent / "data"

# Parameter IDs used by the Research Mode Monte Carlo.
MC_PARAMETER_IDS = {
    "young_effect_spec": "youth_canvass_effect",
    "young_cost_spec": "youth_canvass_cost_per_additional_vote",
    "general_effect_spec": "general_canvass_effect",
    "general_cost_spec": "general_canvass_contact_cost",
    "persistence_spec": "habit_multiplier",
}


def load_sources() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "sources.csv")


def load_parameters() -> pd.DataFrame:
    # Only empty cells are missing; literal "n/a" labels are kept as text.
    return pd.read_csv(
        DATA_DIR / "parameters.csv", keep_default_na=False, na_values=[""]
    )


def source_for_parameter(parameter_id: str) -> pd.DataFrame:
    params = load_parameters()
    sources = load_sources()

    subset = params[params["parameter_id"] == parameter_id].copy()
    if subset.empty:
        return subset

    return subset.merge(
        sources,
        on="source_id",
        how="left",
        suffixes=("_parameter", "_source"),
    )


def get_parameter(parameter_id: str) -> dict:
    params = load_parameters()
    row = params[params["parameter_id"] == parameter_id]

    if row.empty:
        raise KeyError(f"Unknown parameter_id: {parameter_id}")

    return row.iloc[0].to_dict()


def context_sources_for_parameter(parameter_id: str) -> pd.DataFrame:
    """Sources listed as context (not calibration) for a parameter."""
    row = get_parameter(parameter_id)
    raw = row.get("context_source_ids")
    if raw is None or pd.isna(raw) or not str(raw).strip():
        return load_sources().iloc[0:0]
    ids: List[str] = [x.strip() for x in str(raw).split(";") if x.strip()]
    sources = load_sources()
    out = sources[sources["source_id"].isin(ids)].copy()
    out["_order"] = out["source_id"].map({sid: i for i, sid in enumerate(ids)})
    return out.sort_values("_order").drop(columns="_order")


def distribution_spec(parameter_id: str) -> DistributionSpec:
    row = get_parameter(parameter_id)

    def val(key):
        x = row.get(key)
        if x is None or pd.isna(x):
            return None
        return float(x)

    return DistributionSpec(
        distribution=str(row["distribution"]),
        low=float(row["low"]),
        high=float(row["high"]),
        mean=val("mean"),
        sd=val("sd"),
        mode=val("mode"),
    )


def research_mc_specs() -> Dict[str, DistributionSpec]:
    """Distribution specs for run_monte_carlo, keyed by its argument names."""
    return {arg: distribution_spec(pid) for arg, pid in MC_PARAMETER_IDS.items()}


# ---------------------------------------------------------------------------
# Cost comparability (Version 3)
# ---------------------------------------------------------------------------

# Parameters whose values are dollar amounts and would be CPI-adjusted.
COST_PARAMETER_IDS = (
    "youth_canvass_cost_per_additional_vote",
    "general_canvass_contact_cost",
)


def load_cpi() -> pd.DataFrame:
    """Official BLS CPI-U annual averages (see data/cpi.csv and BLS_CPIU)."""
    return pd.read_csv(DATA_DIR / "cpi.csv")


def _parse_year(value) -> int | None:
    try:
        if value is None or pd.isna(value):
            return None
        return int(float(str(value).strip()))
    except (TypeError, ValueError):
        return None


def cpi_adjustment_status(target_year: int) -> tuple[bool, List[str]]:
    """
    Whether every cost parameter can be moved to target_year dollars.

    Returns (ready, problems). The adjustment is only allowed when each cost
    parameter has a verified numeric dollar_year and CPI-U values exist for
    both that year and the target year. Unverified ("TODO: verify") dollar
    years block it; nothing is guessed.
    """
    params = load_parameters().set_index("parameter_id")
    cpi = load_cpi().set_index("year")["cpi_u_annual_avg"]
    problems: List[str] = []
    if target_year not in cpi.index:
        problems.append(f"No BLS CPI-U value stored for target year {target_year}.")
    for pid in COST_PARAMETER_IDS:
        raw = params.loc[pid, "dollar_year"]
        year = _parse_year(raw)
        if year is None:
            problems.append(
                f"`{pid}` has dollar_year '{raw}' (not a verified year)."
            )
        elif year not in cpi.index:
            problems.append(f"No BLS CPI-U value stored for {year} (`{pid}`).")
    return (not problems), problems


def cpi_factor(parameter_id: str, target_year: int) -> float:
    """CPI-U(target_year) / CPI-U(dollar_year) for one cost parameter."""
    ready, problems = cpi_adjustment_status(target_year)
    if not ready:
        raise ValueError("; ".join(problems))
    year = _parse_year(get_parameter(parameter_id)["dollar_year"])
    cpi = load_cpi().set_index("year")["cpi_u_annual_avg"]
    return float(cpi.loc[target_year] / cpi.loc[year])


def scale_spec(spec: DistributionSpec, factor: float) -> DistributionSpec:
    """Multiply every location/scale field of a distribution by factor."""
    def mul(x):
        return None if x is None else x * factor

    return DistributionSpec(
        distribution=spec.distribution,
        low=spec.low * factor,
        high=spec.high * factor,
        mean=mul(spec.mean),
        sd=mul(spec.sd),
        mode=mul(spec.mode),
    )


def research_mc_specs_adjusted(target_year: int | None) -> Dict[str, DistributionSpec]:
    """research_mc_specs(), with cost specs in target_year dollars if given."""
    specs = research_mc_specs()
    if target_year is None:
        return specs
    for arg, pid in MC_PARAMETER_IDS.items():
        if pid in COST_PARAMETER_IDS:
            specs[arg] = scale_spec(specs[arg], cpi_factor(pid, target_year))
    return specs
