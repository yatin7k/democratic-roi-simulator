"""Data integrity and the CPI adjustment gate."""
import pandas as pd
import pytest

import research
from research import (
    load_parameters,
    load_sources,
    load_cpi,
    context_sources_for_parameter,
    cpi_adjustment_status,
    cpi_factor,
    scale_spec,
    research_mc_specs_adjusted,
    research_mc_specs,
)
from simulation import DistributionSpec


def test_parameter_sources_exist():
    params = load_parameters()
    ids = set(load_sources()["source_id"])
    for sid in params["source_id"]:
        assert sid == "SCENARIO" or sid in ids
    for raw in params["context_source_ids"].dropna():
        for sid in raw.split(";"):
            assert sid in ids


def test_new_sources_and_delta_context():
    ids = set(load_sources()["source_id"])
    assert {"MEREDITH2009", "FMV2016", "BLS_CPIU"} <= ids
    ctx = context_sources_for_parameter("youth_persistence_premium")["source_id"].tolist()
    assert ctx == ["MEREDITH2009", "FMV2016", "GGS2003", "DINAS2024", "PLUTZER2002"]


def test_parameters_have_comparability_columns():
    params = load_parameters().set_index("parameter_id")
    assert {"dollar_year", "cost_definition"} <= set(params.columns)
    assert params.loc["general_canvass_contact_cost", "cost_definition"] == "per_contact"
    assert (
        params.loc["youth_canvass_cost_per_additional_vote", "cost_definition"]
        == "per_additional_vote"
    )


def test_cpi_table_is_complete():
    cpi = load_cpi()
    assert list(cpi["year"]) == list(range(1998, 2026))
    assert (cpi["cpi_u_annual_avg"].diff().dropna() != 0).all()
    assert set(cpi["source_id"]) == {"BLS_CPIU"}


def test_cpi_adjustment_blocked_while_dollar_year_unverified():
    ready, problems = cpi_adjustment_status(2024)
    assert not ready
    assert any("youth_canvass_cost_per_additional_vote" in p for p in problems)
    with pytest.raises(ValueError):
        cpi_factor("general_canvass_contact_cost", 2024)
    assert research_mc_specs_adjusted(None) == research_mc_specs()


def test_cpi_adjustment_when_years_verified(monkeypatch):
    params = load_parameters()
    params.loc[
        params["parameter_id"] == "youth_canvass_cost_per_additional_vote", "dollar_year"
    ] = "2006"
    monkeypatch.setattr(research, "load_parameters", lambda: params.copy())
    ready, problems = cpi_adjustment_status(2024)
    assert ready, problems
    cpi = load_cpi().set_index("year")["cpi_u_annual_avg"]
    assert cpi_factor("general_canvass_contact_cost", 2024) == pytest.approx(
        cpi[2024] / cpi[1998]
    )
    specs = research_mc_specs_adjusted(2024)
    assert specs["general_cost_spec"].mean == pytest.approx(1.5 * cpi[2024] / cpi[1998])


def test_scale_spec():
    s = scale_spec(DistributionSpec("truncnorm", 0.0, 2.0, 1.0, 0.5), 2.0)
    assert (s.low, s.high, s.mean, s.sd, s.mode) == (0.0, 4.0, 2.0, 1.0, None)
