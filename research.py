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
    return pd.read_csv(DATA_DIR / "parameters.csv")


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
