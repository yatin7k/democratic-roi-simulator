"""Optional extensions: off by default, and each does exactly what it says."""
from pathlib import Path

import numpy as np
import pytest

from model import (
    VoterGroup,
    Extensions,
    effective_groups,
    democratic_roi,
    organizational_roi,
    reversal_decomposition,
    reversal_window,
)
from research import research_mc_specs
from simulation import run_monte_carlo, summarize_mc

MC = dict(
    young_cost_mode="cpv_derived", young_support=0.55, general_support=0.55,
    beta=0.95, horizon=4, lambda_internalization=0.5, n=10000, seed=42,
)
Y = VoterGroup("Y", 5.0, 0.03, 0.55, 0.60)
E = VoterGroup("E", 5.0, 0.05, 0.55, 0.15)


def run(**kw):
    return run_monte_carlo(**{**MC, **research_mc_specs(), **kw})


def test_defaults_are_off_and_reproduce_core_model():
    assert not Extensions().active
    a = run(persistence_premium=0.2)
    b = run(persistence_premium=0.2, lost_contact_rate=0.0,
            household_multiplier=1.0, established_persistence_ceiling=None)
    assert a.equals(b)
    assert summarize_mc(run())["young_current_preferred_rate"] == pytest.approx(0.8257)


def test_mobility_is_geometric_decline_in_effective_lambda():
    mu, lam, beta, T = 0.2, 0.7, 0.95, 4
    young_org = effective_groups(Y, E, Extensions(lost_contact_rate=mu))["young_org"]
    by_hand = (
        Y.support_probability * Y.mobilization_effect
        + sum(
            lam * (1 - mu) ** t * beta ** t
            * Y.support_probability * Y.mobilization_effect * Y.persistence ** t
            for t in range(1, T + 1)
        )
    ) / Y.cost
    assert organizational_roi(young_org, lam, beta, T) == pytest.approx(by_hand)


def test_mobility_affects_org_roi_only():
    base = run(persistence_premium=0.2)
    mob = run(persistence_premium=0.2, lost_contact_rate=0.3)
    np.testing.assert_allclose(base["young_democratic_roi"], mob["young_democratic_roi"])
    assert (mob["young_org_slope"] < base["young_org_slope"]).all()
    assert summarize_mc(mob)["intertemporal_reversal_rate"] <= summarize_mc(base)["intertemporal_reversal_rate"]
    full = run(persistence_premium=0.2, lost_contact_rate=1.0)
    assert (full["young_org_slope"] == 0).all()


def test_spillover_scales_future_term_of_democratic_roi_only():
    h = 1.5
    for g in (Y, E):
        base = democratic_roi(g, 0.95, 4)
        current = g.mobilization_effect / g.cost
        assert democratic_roi(g, 0.95, 4, h) == pytest.approx(current + h * (base - current))
    base = run(persistence_premium=0.1)
    spill = run(persistence_premium=0.1, household_multiplier=h)
    np.testing.assert_allclose(base["young_org_roi"], spill["young_org_roi"])
    with pytest.raises(ValueError):
        democratic_roi(Y, 0.95, 4, 0.9)


def test_ceiling_caps_established_persistence_only():
    base = run(persistence_premium=0.1)
    capped = run(persistence_premium=0.1, established_persistence_ceiling=0.06)
    assert capped["general_persistence"].max() <= 0.06
    np.testing.assert_allclose(base["young_persistence"], capped["young_persistence"])
    eff = effective_groups(Y, E, Extensions(established_persistence_ceiling=0.1))
    assert eff["established"].persistence == 0.1
    assert eff["young_demo"].persistence == Y.persistence


@pytest.mark.parametrize("ext", [
    Extensions(lost_contact_rate=0.3),
    Extensions(household_multiplier=1.4),
    Extensions(established_persistence_ceiling=0.05),
    Extensions(0.2, 1.3, 0.1),
])
def test_decomposition_with_extensions_matches_brute_force(ext):
    eff = effective_groups(Y, E, ext)
    yo, yd, e = eff["young_org"], eff["young_demo"], eff["established"]
    d = reversal_decomposition(Y, E, 0.95, 4, ext)
    org = lambda g, l: organizational_roi(g, l, 0.95, 4)
    brute_inter = (org(yo, 0) - org(e, 0)) * (org(yo, 1) - org(e, 1)) < 0
    assert d["intertemporal_reversal"] == brute_inter
    assert reversal_window(yo, e, 0.95, 4)["in_window"] == (
        org(e, 0) > org(yo, 0) and org(yo, 1) > org(e, 1)
    )
    dem = lambda g: democratic_roi(g, 0.95, 4, ext.household_multiplier)
    assert d["democratic_gap"] == pytest.approx(dem(yd) - dem(e))


@pytest.mark.parametrize("bad", [
    dict(lost_contact_rate=-0.1), dict(lost_contact_rate=1.1),
    dict(household_multiplier=0.5), dict(established_persistence_ceiling=1.5),
])
def test_invalid_extensions_rejected(bad):
    with pytest.raises(ValueError):
        Extensions(**bad).validate()


def test_app_with_extensions_enabled():
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    app = str(Path(__file__).resolve().parents[1] / "app.py")
    at = AppTest.from_file(app, default_timeout=180)
    at.query_params["mode"] = "research"
    at.query_params["delta"] = "0.2"
    at.run()
    assert not any("extensions active" in w.value for w in at.warning)
    for cb in at.sidebar.checkbox:
        cb.check()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("extensions active" in w.value for w in at.warning)
