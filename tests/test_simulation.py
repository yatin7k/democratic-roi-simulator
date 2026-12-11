"""Monte Carlo: Δ behavior, decomposition, and the Version 2 regression numbers."""
import numpy as np
import pytest

from research import research_mc_specs
from simulation import (
    run_monte_carlo,
    summarize_mc,
    delta_sweep,
    first_appearance,
    youth_preferred_probability,
)

DEFAULTS = dict(
    young_cost_mode="cpv_derived",
    young_support=0.55,
    general_support=0.55,
    beta=0.95,
    horizon=4,
    lambda_internalization=0.5,
    n=10000,
    seed=42,
)


def run(**overrides):
    kwargs = {**DEFAULTS, **research_mc_specs(), **overrides}
    return run_monte_carlo(**kwargs)


def test_regression_delta_zero_defaults():
    """Version 2 defaults (Δ=0): reproduces the verified baseline exactly."""
    mc = run()
    sm = summarize_mc(mc)
    assert sm["young_current_preferred_rate"] == pytest.approx(0.826, abs=0.001)
    assert sm["young_current_preferred_rate"] == pytest.approx(0.8257, abs=1e-9)
    assert sm["combined_reversal_rate"] == 0.0
    assert sm["paradox_rate"] == 0.0
    assert sm["lambda_crossing_rate"] == 0.0
    assert sm["young_cost_median"] == pytest.approx(1.06, abs=0.01)
    assert sm["general_cost_median"] == pytest.approx(1.50)


@pytest.mark.parametrize("supports", [(0.55, 0.55), (0.60, 0.50), (0.45, 0.65)])
def test_equal_rho_means_no_intertemporal_reversal(supports):
    ys, es = supports
    mc = run(young_support=ys, general_support=es, persistence_premium=0.0, n=4000)
    assert np.array_equal(mc["young_persistence"], mc["general_persistence"])
    assert not mc["intertemporal_reversal"].any()
    assert mc["lambda_star"].isna().all()


def test_unequal_supports_reversal_is_partisan_only_at_delta_zero():
    sm = summarize_mc(run(young_support=0.60, general_support=0.50))
    assert sm["combined_reversal_rate"] > 0
    assert sm["intertemporal_reversal_rate"] == 0.0
    assert sm["combined_reversal_rate"] == pytest.approx(sm["partisan_reversal_rate"])


def test_positive_delta_creates_intertemporal_reversals():
    mc = run(persistence_premium=0.2)
    sm = summarize_mc(mc)
    assert np.all(mc["young_persistence"] >= mc["general_persistence"])
    assert sm["intertemporal_reversal_rate"] > 0
    # λ* in [0,1] iff the λ=0 and λ=1 rankings differ.
    assert sm["lambda_crossing_rate"] == pytest.approx(sm["intertemporal_reversal_rate"])
    # Bounded by the share of runs where established voters win on current ROI.
    assert sm["intertemporal_reversal_rate"] <= 1 - sm["young_current_preferred_rate"] + 1e-12


def test_lambda_star_equalizes_org_roi_in_monte_carlo():
    mc = run(persistence_premium=0.3).dropna(subset=["lambda_star"])
    assert len(mc) > 0
    lam = mc["lambda_star"]
    y = mc["young_org_intercept"] + lam * mc["young_org_slope"]
    e = mc["general_org_intercept"] + lam * mc["general_org_slope"]
    np.testing.assert_allclose(y, e, rtol=1e-9)


def test_persistence_cap():
    mc = run(persistence_premium=0.95, n=1000)
    assert mc["young_persistence"].max() <= 0.99


def test_delta_sweep_and_first_appearance():
    sweep = delta_sweep([0.0, 0.1, 0.2], **{**DEFAULTS, **research_mc_specs(), "n": 2000})
    assert sweep.loc[0, "intertemporal_reversal_rate"] == 0.0
    assert sweep["intertemporal_reversal_rate"].is_monotonic_increasing
    assert first_appearance(sweep, "lambda_crossing_rate") == pytest.approx(0.1)
    assert first_appearance(sweep.iloc[:1], "lambda_crossing_rate") is None


def test_youth_preferred_probability_matches_summary():
    mc = run(persistence_premium=0.1, n=3000)
    curve = youth_preferred_probability(mc, [0.0, 0.5, 1.0])
    assert curve.loc[1, "probability"] == pytest.approx(mc["young_org_preferred"].mean())
    assert curve.loc[0, "probability"] == pytest.approx(mc["young_current_preferred"].mean())


def test_negative_delta_rejected():
    with pytest.raises(ValueError):
        run(persistence_premium=-0.1, n=10)
