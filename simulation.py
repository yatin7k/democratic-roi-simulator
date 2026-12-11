from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict, Iterable
import numpy as np
import pandas as pd

from model import VoterGroup, DEFAULT_PERSISTENCE_CAP, Extensions


@dataclass(frozen=True)
class DistributionSpec:
    distribution: str
    low: float
    high: float
    mean: Optional[float] = None
    sd: Optional[float] = None
    mode: Optional[float] = None


def sample(spec: DistributionSpec, n: int, rng) -> np.ndarray:
    dist = spec.distribution.lower()

    if dist == "fixed":
        value = spec.mean if spec.mean is not None else spec.low
        return np.full(n, float(value))

    if dist == "uniform":
        return rng.uniform(spec.low, spec.high, n)

    if dist == "triangular":
        if spec.mode is None:
            raise ValueError("Triangular distribution requires mode")
        return rng.triangular(spec.low, spec.mode, spec.high, n)

    if dist == "truncnorm":
        if spec.mean is None or spec.sd is None:
            raise ValueError("truncnorm requires mean and sd")

        # Rejection sampling avoids a scipy dependency.
        out = np.empty(n)
        filled = 0
        while filled < n:
            draw_count = max(1000, (n - filled) * 2)
            draws = rng.normal(spec.mean, spec.sd, draw_count)
            draws = draws[(draws >= spec.low) & (draws <= spec.high)]
            take = min(len(draws), n - filled)
            if take:
                out[filled:filled + take] = draws[:take]
                filled += take
        return out

    raise ValueError(f"Unsupported distribution: {spec.distribution}")


def _long_run_roi(cost, effect, persistence, beta, horizon, household_multiplier=1.0):
    future = np.zeros_like(effect)
    for t in range(1, horizon + 1):
        future += (
            (beta ** t)
            * effect
            * (persistence ** t)
        )
    return (effect + household_multiplier * future) / cost


def _org_components(cost, effect, support, persistence, beta, horizon):
    intercept = support * effect / cost
    future = np.zeros_like(effect)

    for t in range(1, horizon + 1):
        future += (
            (beta ** t)
            * support
            * effect
            * (persistence ** t)
        )

    slope = future / cost
    return intercept, slope


def run_monte_carlo(
    *,
    young_effect_spec: DistributionSpec,
    young_cost_mode: str,
    young_cost_spec: DistributionSpec,
    general_effect_spec: DistributionSpec,
    general_cost_spec: DistributionSpec,
    persistence_spec: DistributionSpec,
    young_support: float,
    general_support: float,
    beta: float,
    horizon: int,
    lambda_internalization: float,
    n: int = 10000,
    seed: int = 42,
    persistence_premium: float = 0.0,
    persistence_cap: float = DEFAULT_PERSISTENCE_CAP,
    lost_contact_rate: float = 0.0,
    household_multiplier: float = 1.0,
    established_persistence_ceiling: Optional[float] = None,
) -> pd.DataFrame:
    """
    Literature-calibrated exploratory Monte Carlo.

    young_cost_mode:
      - "direct": young_cost_spec is cost/contact
      - "cpv_derived": young_cost_spec is cost/additional-vote and
                       cost/contact = effect * cost/additional-vote

    Persistence (Version 3): rho_E is drawn from persistence_spec and
        rho_Y = min(rho_E + persistence_premium, persistence_cap).
    persistence_premium (Delta) is a SCENARIO VARIABLE, not an empirical
    estimate. With Delta = 0 both groups share the same draw (the Version 2
    behavior), so the time horizon and lambda cannot flip any ranking.

    Optional extensions (OFF by default; see model.Extensions):
      lost_contact_rate (mobility): young R^O uses rho_Y * (1 - mu)
      household_multiplier (spillover): multiplies the future term of R^D
      established_persistence_ceiling (ceiling): rho_E_eff = min(rho_E, cap),
        applied after rho_Y is formed
    """
    if persistence_premium < 0:
        raise ValueError("persistence_premium must be >= 0")
    Extensions(
        lost_contact_rate, household_multiplier, established_persistence_ceiling
    ).validate()
    rng = np.random.default_rng(seed)

    y_effect = sample(young_effect_spec, n, rng)
    e_effect = sample(general_effect_spec, n, rng)

    if young_cost_mode == "cpv_derived":
        y_cpv = sample(young_cost_spec, n, rng)
        y_cost = y_effect * y_cpv
    else:
        y_cost = sample(young_cost_spec, n, rng)

    e_cost = sample(general_cost_spec, n, rng)

    # rho_E from the evidence band; rho_Y adds the scenario premium Delta.
    # (Draw order is unchanged from Version 2 so Delta = 0 reproduces it.)
    e_persistence = sample(persistence_spec, n, rng)
    y_persistence = np.minimum(
        e_persistence + persistence_premium, persistence_cap
    )
    if established_persistence_ceiling is not None:
        e_persistence = np.minimum(e_persistence, established_persistence_ceiling)
    y_org_persistence = y_persistence * (1 - lost_contact_rate)

    y_support = np.full(n, young_support)
    e_support = np.full(n, general_support)

    y_current = y_support * y_effect / y_cost
    e_current = e_support * e_effect / e_cost

    y_demo = _long_run_roi(
        y_cost, y_effect, y_persistence, beta, horizon, household_multiplier
    )
    e_demo = _long_run_roi(
        e_cost, e_effect, e_persistence, beta, horizon, household_multiplier
    )

    current_gap = y_current - e_current
    democratic_gap = y_demo - e_demo
    # Combined reversal (Version 2 "paradox"): R^C vs R^D.
    paradox = (current_gap * democratic_gap) < 0

    # Partisan reversal: ranking by s*m/c vs ranking by m/c.
    raw_current_gap = y_effect / y_cost - e_effect / e_cost
    partisan_reversal = (current_gap * raw_current_gap) < 0

    y_intercept, y_slope = _org_components(
        y_cost, y_effect, y_support, y_org_persistence, beta, horizon
    )
    e_intercept, e_slope = _org_components(
        e_cost, e_effect, e_support, e_persistence, beta, horizon
    )

    # Intertemporal reversal: R^O at λ=0 vs λ=1 with s held fixed.
    org0_gap = y_intercept - e_intercept
    org1_gap = (y_intercept + y_slope) - (e_intercept + e_slope)
    intertemporal_reversal = (org0_gap * org1_gap) < 0

    y_org = y_intercept + lambda_internalization * y_slope
    e_org = e_intercept + lambda_internalization * e_slope

    denom = y_slope - e_slope
    lambda_star = np.full(n, np.nan)

    valid = np.abs(denom) > 1e-12
    lambda_star[valid] = (
        e_intercept[valid] - y_intercept[valid]
    ) / denom[valid]

    lambda_star[
        (lambda_star < 0) | (lambda_star > 1)
    ] = np.nan

    return pd.DataFrame(
        {
            "young_effect": y_effect,
            "general_effect": e_effect,
            "young_cost": y_cost,
            "general_cost": e_cost,
            "young_persistence": y_persistence,
            "general_persistence": e_persistence,
            "young_current_roi": y_current,
            "general_current_roi": e_current,
            "young_democratic_roi": y_demo,
            "general_democratic_roi": e_demo,
            "young_org_roi": y_org,
            "general_org_roi": e_org,
            "young_org_intercept": y_intercept,
            "young_org_slope": y_slope,
            "general_org_intercept": e_intercept,
            "general_org_slope": e_slope,
            "paradox": paradox,
            "combined_reversal": paradox,
            "partisan_reversal": partisan_reversal,
            "intertemporal_reversal": intertemporal_reversal,
            "young_current_preferred": current_gap > 0,
            "young_org_preferred": y_org > e_org,
            "lambda_star": lambda_star,
        }
    )


def summarize_mc(results: pd.DataFrame) -> Dict[str, float]:
    valid_lambda = results["lambda_star"].dropna()

    summary = {
        "n": len(results),
        "paradox_rate": float(results["paradox"].mean()),
        "combined_reversal_rate": float(results["combined_reversal"].mean()),
        "partisan_reversal_rate": float(results["partisan_reversal"].mean()),
        "intertemporal_reversal_rate": float(
            results["intertemporal_reversal"].mean()
        ),
        "young_current_preferred_rate": float(
            results["young_current_preferred"].mean()
        ),
        "young_cost_median": float(results["young_cost"].median()),
        "general_cost_median": float(results["general_cost"].median()),
        "young_org_preferred_rate": float(
            results["young_org_preferred"].mean()
        ),
        "lambda_crossing_rate": float(
            results["lambda_star"].notna().mean()
        ),
    }

    if len(valid_lambda):
        summary.update(
            {
                "lambda_median": float(valid_lambda.median()),
                "lambda_p10": float(valid_lambda.quantile(0.10)),
                "lambda_p90": float(valid_lambda.quantile(0.90)),
            }
        )
    else:
        summary.update(
            {
                "lambda_median": float("nan"),
                "lambda_p10": float("nan"),
                "lambda_p90": float("nan"),
            }
        )

    return summary


def youth_preferred_probability(
    results: pd.DataFrame,
    lambdas: Iterable[float],
) -> pd.DataFrame:
    """
    P(young organizational ROI > general organizational ROI) at each λ,
    rebuilt from the stored per-run affine components (intercept + λ*slope).
    """
    y_i = results["young_org_intercept"].to_numpy()
    y_s = results["young_org_slope"].to_numpy()
    e_i = results["general_org_intercept"].to_numpy()
    e_s = results["general_org_slope"].to_numpy()
    lams = np.asarray(list(lambdas), dtype=float)
    probs = [float(np.mean((y_i + lam * y_s) > (e_i + lam * e_s))) for lam in lams]
    return pd.DataFrame({"lambda": lams, "probability": probs})


def delta_sweep(
    deltas: Iterable[float],
    **mc_kwargs,
) -> pd.DataFrame:
    """
    Re-run the Monte Carlo at each youth persistence premium Delta.

    Every Delta uses the same seed (common random numbers), so differences
    across Delta come from Delta alone, not from fresh sampling noise.
    mc_kwargs are passed to run_monte_carlo (except persistence_premium).
    """
    mc_kwargs = dict(mc_kwargs)
    mc_kwargs.pop("persistence_premium", None)
    rows = []
    for d in deltas:
        results = run_monte_carlo(persistence_premium=float(d), **mc_kwargs)
        row = summarize_mc(results)
        row["delta"] = float(d)
        rows.append(row)
    return pd.DataFrame(rows)


def first_appearance(
    sweep: pd.DataFrame,
    column: str = "lambda_crossing_rate",
    min_rate: float = 0.0,
) -> Optional[float]:
    """Smallest Delta in the sweep whose rate in `column` exceeds min_rate."""
    hits = sweep.loc[sweep[column] > min_rate, "delta"]
    return None if hits.empty else float(hits.min())
