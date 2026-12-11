"""Deterministic model: closed forms, Proposition 1 and the reversal decomposition."""
import itertools
import math

import pytest

from model import (
    VoterGroup,
    current_election_roi,
    democratic_roi,
    organizational_roi,
    organizational_components,
    exact_lambda_threshold,
    persistence_sum,
    youth_persistence,
    reversal_window,
    reversal_decomposition,
)


def G(name, cost, m, s, rho):
    return VoterGroup(name, cost, m, s, rho)


ILLUSTRATIVE_Y = G("Y", 5.0, 0.03, 0.55, 0.60)
ILLUSTRATIVE_E = G("E", 5.0, 0.05, 0.55, 0.15)


def geometric_K(rho, beta, T):
    x = beta * rho
    if math.isclose(x, 1.0):
        return float(T)
    return x * (1 - x ** T) / (1 - x)


@pytest.mark.parametrize("rho", [0.0, 0.075, 0.3, 0.6, 0.99])
@pytest.mark.parametrize("beta", [0.0, 0.5, 0.95, 1.0])
@pytest.mark.parametrize("T", [0, 1, 4, 10])
def test_model_matches_closed_forms(rho, beta, T):
    g = G("g", 2.0, 0.08, 0.55, rho)
    K = geometric_K(rho, beta, T)
    x = 0.55 * 0.08 / 2.0
    assert persistence_sum(rho, beta, T) == pytest.approx(K)
    assert current_election_roi(g) == pytest.approx(x)
    assert democratic_roi(g, beta, T) == pytest.approx(0.08 * (1 + K) / 2.0)
    for lam in (0.0, 0.3, 1.0):
        assert organizational_roi(g, lam, beta, T) == pytest.approx(x * (1 + lam * K))
    intercept, slope = organizational_components(g, beta, T)
    assert intercept == pytest.approx(x)
    assert slope == pytest.approx(x * K)


def test_youth_persistence_rule():
    assert youth_persistence(0.075, 0.0) == 0.075
    assert youth_persistence(0.075, 0.2) == pytest.approx(0.275)
    assert youth_persistence(0.9, 0.5) == 0.99
    with pytest.raises(ValueError):
        youth_persistence(0.1, -0.01)


def test_exact_threshold_matches_closed_form_illustrative():
    w = reversal_window(ILLUSTRATIVE_Y, ILLUSTRATIVE_E, 0.95, 4)
    a, ky, ke = w["a"], w["K_Y"], w["K_E"]
    closed = (1 - a) / (a * ky - ke)
    assert w["in_window"]
    assert w["lambda_star"] == pytest.approx(closed)
    assert exact_lambda_threshold(ILLUSTRATIVE_Y, ILLUSTRATIVE_E, 0.95, 4) == pytest.approx(closed)


GRID = list(
    itertools.product(
        [0.5, 1.0, 2.0],          # c_Y
        [0.03, 0.07, 0.10],       # m_Y
        [0.45, 0.55, 0.65],       # s_Y
        [0.05, 0.3, 0.6, 0.9],    # rho_Y
        [0.05, 0.15, 0.4],        # rho_E
        [0.8, 0.95],              # beta
        [1, 4, 8],                # T
    )
)
E_BASE = dict(cost=1.5, m=0.098, s=0.55)


@pytest.mark.parametrize("cy,my,sy,ry,re,beta,T", GRID)
def test_reversal_window_agrees_with_brute_force(cy, my, sy, ry, re, beta, T):
    y = G("Y", cy, my, sy, ry)
    e = G("E", E_BASE["cost"], E_BASE["m"], E_BASE["s"], re)
    w = reversal_window(y, e, beta, T)

    org = lambda g, lam: organizational_roi(g, lam, beta, T)
    brute = org(e, 0.0) > org(y, 0.0) and org(y, 1.0) > org(e, 1.0)
    assert w["in_window"] == brute

    # exact_lambda_threshold must agree with the closed form whenever valid.
    exact = exact_lambda_threshold(y, e, beta, T)
    if w["lambda_star"] is None:
        assert exact is None
    else:
        assert exact == pytest.approx(w["lambda_star"], rel=1e-9, abs=1e-12)
        # At λ*, both organizational ROIs are equal.
        lam = w["lambda_star"]
        assert org(y, lam) == pytest.approx(org(e, lam), rel=1e-9, abs=1e-15)

    if w["in_window"]:
        assert w["lambda_star"] is not None and 0 < w["lambda_star"] < 1


def test_infinite_horizon_bound_is_limit_of_finite_bound():
    y = G("Y", 1.0, 0.08, 0.55, 0.5)
    e = G("E", 1.0, 0.08, 0.55, 0.1)
    w = reversal_window(y, e, 0.95, 400)
    assert w["lower_bound"] == pytest.approx(w["lower_bound_infinite_horizon"], rel=1e-9)
    assert w["lower_bound_infinite_horizon"] == pytest.approx((1 - 0.95 * 0.5) / (1 - 0.95 * 0.1))


@pytest.mark.parametrize("rho", [0.05, 0.3, 0.8])
@pytest.mark.parametrize("my", [0.03, 0.06, 0.12])
def test_equal_persistence_never_reverses(rho, my):
    y = G("Y", 1.0, my, 0.55, rho)
    e = G("E", 1.0, 0.06, 0.55, rho)
    w = reversal_window(y, e, 0.95, 4)
    d = reversal_decomposition(y, e, 0.95, 4)
    assert not w["in_window"]
    assert w["lambda_star"] is None or w["a"] == pytest.approx(1.0)
    assert exact_lambda_threshold(y, e, 0.95, 4) is None
    assert not d["intertemporal_reversal"]


def test_window_verdicts():
    # Young already win on current ROI.
    y = G("Y", 1.0, 0.09, 0.55, 0.075)
    e = G("E", 1.5, 0.098, 0.55, 0.075)
    assert reversal_window(y, e, 0.95, 4)["case"] == "young_already_win"
    # Established win, no persistence advantage.
    y2 = G("Y", 2.0, 0.09, 0.55, 0.075)
    assert reversal_window(y2, e, 0.95, 4)["case"] == "no_persistence_advantage"
    # Established win, small advantage.
    y3 = G("Y", 2.0, 0.09, 0.55, 0.10)
    assert reversal_window(y3, e, 0.95, 4)["case"] == "advantage_too_small"
    assert reversal_window(ILLUSTRATIVE_Y, ILLUSTRATIVE_E, 0.95, 4)["case"] == "inside_window"


def test_decomposition_separates_partisan_from_intertemporal():
    # Same m/c and persistence; only support differs -> partisan only.
    y = G("Y", 1.0, 0.08, 0.60, 0.1)
    e = G("E", 1.0, 0.085, 0.50, 0.1)
    d = reversal_decomposition(y, e, 0.95, 4)
    assert d["partisan_reversal"]
    assert not d["intertemporal_reversal"]
    assert d["combined_reversal"]  # Version 2 metric is fooled by partisanship

    # Equal support, persistence gap -> intertemporal (and combined), not partisan.
    d2 = reversal_decomposition(ILLUSTRATIVE_Y, ILLUSTRATIVE_E, 0.95, 4)
    assert not d2["partisan_reversal"]
    assert d2["intertemporal_reversal"]
    assert d2["combined_reversal"]
