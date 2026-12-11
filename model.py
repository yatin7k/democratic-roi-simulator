from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict, Tuple, List
import math


@dataclass(frozen=True)
class VoterGroup:
    """Stylized voter-group parameters."""
    name: str
    cost: float
    mobilization_effect: float
    support_probability: float
    persistence: float

    def validate(self) -> None:
        if self.cost <= 0:
            raise ValueError("cost must be > 0")
        for label, value in [
            ("mobilization_effect", self.mobilization_effect),
            ("support_probability", self.support_probability),
            ("persistence", self.persistence),
        ]:
            if not 0 <= value <= 1:
                raise ValueError(f"{label} must be between 0 and 1")


def _validate_common(beta: float, horizon: int) -> None:
    if not 0 <= beta <= 1:
        raise ValueError("beta must be between 0 and 1")
    if horizon < 0:
        raise ValueError("horizon must be >= 0")


DEFAULT_PERSISTENCE_CAP = 0.99


def youth_persistence(
    rho_established: float,
    premium: float = 0.0,
    cap: float = DEFAULT_PERSISTENCE_CAP,
) -> float:
    """
    Version 3 group-specific persistence rule:
        rho_Y = min(rho_E + Delta, cap)

    Delta (the "youth persistence premium") is a SCENARIO VARIABLE, not an
    empirical estimate.
    """
    if premium < 0:
        raise ValueError("persistence premium must be >= 0")
    return min(rho_established + premium, cap)


def persistence_sum(rho: float, beta: float, horizon: int) -> float:
    """
    K_g = sum_{t=1}^{T} (beta * rho_g)^t, the discounted downstream multiplier.
    S_g = 1 + K_g is the full (current + future) multiplier.
    """
    _validate_common(beta, horizon)
    x = beta * rho
    return sum(x ** t for t in range(1, horizon + 1))


def downstream_effect(group: VoterGroup, t: int) -> float:
    """
    Persistence structure (Versions 2-3):
        p_(g,t) = m_g * rho_g^t

    rho is best interpreted as a modeling persistence multiplier.
    """
    group.validate()
    if t < 1:
        raise ValueError("t must be >= 1")
    return group.mobilization_effect * (group.persistence ** t)


def current_election_roi(group: VoterGroup) -> float:
    """
    Candidate-specific current-election return:
        R^C_g = (s_g * m_g) / c_g
    """
    group.validate()
    return group.support_probability * group.mobilization_effect / group.cost


def democratic_roi(
    group: VoterGroup,
    beta: float = 1.0,
    horizon: int = 4,
    household_multiplier: float = 1.0,
) -> float:
    """
    Long-run democratic-participation return:
        R^D_g = [m_g + h * Σ(beta^t p_(g,t))] / c_g

    h (household_multiplier, default 1) is the optional spillover extension:
    a scenario multiplier on the downstream (future) participation term.
    """
    group.validate()
    _validate_common(beta, horizon)
    if household_multiplier < 1:
        raise ValueError("household_multiplier must be >= 1")

    future = sum(
        (beta ** t) * downstream_effect(group, t)
        for t in range(1, horizon + 1)
    )
    return (group.mobilization_effect + household_multiplier * future) / group.cost


def organizational_roi(
    group: VoterGroup,
    lambda_internalization: float,
    beta: float = 1.0,
    horizon: int = 4,
    future_support_probability: Optional[float] = None,
) -> float:
    """
    Organization-specific return:
        R^O_(g,j) =
        [s_(g,0)m_g + λ_j Σ(beta^t s_(g,t)p_(g,t))] / c_g

    Future support probability defaults to present support probability.
    """
    group.validate()
    _validate_common(beta, horizon)

    if not 0 <= lambda_internalization <= 1:
        raise ValueError("lambda must be between 0 and 1")

    future_s = (
        group.support_probability
        if future_support_probability is None
        else future_support_probability
    )

    if not 0 <= future_s <= 1:
        raise ValueError("future_support_probability must be between 0 and 1")

    current = group.support_probability * group.mobilization_effect

    future = sum(
        (beta ** t)
        * future_s
        * downstream_effect(group, t)
        for t in range(1, horizon + 1)
    )

    return (current + lambda_internalization * future) / group.cost


def organizational_components(
    group: VoterGroup,
    beta: float = 1.0,
    horizon: int = 4,
) -> Tuple[float, float]:
    """
    Affine decomposition:
        R^O_g(λ) = intercept + λ*slope
    """
    group.validate()
    _validate_common(beta, horizon)

    intercept = current_election_roi(group)
    slope = sum(
        (beta ** t)
        * group.support_probability
        * downstream_effect(group, t)
        for t in range(1, horizon + 1)
    ) / group.cost

    return intercept, slope


def exact_lambda_threshold(
    group_a: VoterGroup,
    group_b: VoterGroup,
    beta: float = 1.0,
    horizon: int = 4,
) -> Optional[float]:
    """
    Solve exactly for λ* such that R^O_a(λ*) = R^O_b(λ*).

    Returns None when the lines do not cross within [0,1] or are parallel.
    """
    a0, a1 = organizational_components(group_a, beta, horizon)
    b0, b1 = organizational_components(group_b, beta, horizon)

    denom = a1 - b1
    if math.isclose(denom, 0.0, abs_tol=1e-15):
        return None

    threshold = (b0 - a0) / denom
    return threshold if 0 <= threshold <= 1 else None


def compare_groups(
    group_a: VoterGroup,
    group_b: VoterGroup,
    beta: float = 1.0,
    horizon: int = 4,
    household_multiplier: float = 1.0,
) -> Dict[str, object]:
    ca = current_election_roi(group_a)
    cb = current_election_roi(group_b)
    da = democratic_roi(group_a, beta, horizon, household_multiplier)
    db = democratic_roi(group_b, beta, horizon, household_multiplier)

    def winner(a: float, b: float) -> str:
        if math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15):
            return "Tie"
        return group_a.name if a > b else group_b.name

    cw = winner(ca, cb)
    dw = winner(da, db)

    return {
        "current_roi": {group_a.name: ca, group_b.name: cb},
        "democratic_roi": {group_a.name: da, group_b.name: db},
        "current_winner": cw,
        "democratic_winner": dw,
        "democratic_roi_paradox": (
            cw != "Tie" and dw != "Tie" and cw != dw
        ),
    }


def roi_curve(
    group: VoterGroup,
    lambdas: List[float],
    beta: float = 1.0,
    horizon: int = 4,
) -> List[float]:
    return [
        organizational_roi(group, lam, beta, horizon)
        for lam in lambdas
    ]


def _strict_sign(x: float, tol: float = 1e-15) -> int:
    if abs(x) <= tol:
        return 0
    return 1 if x > 0 else -1


def _flipped(gap_a: float, gap_b: float) -> bool:
    """True when two Young-minus-Established gaps have strictly opposite signs."""
    return _strict_sign(gap_a) * _strict_sign(gap_b) < 0


def reversal_decomposition(
    group_y: VoterGroup,
    group_e: VoterGroup,
    beta: float = 1.0,
    horizon: int = 4,
    ext: Optional["Extensions"] = None,
) -> Dict[str, object]:
    """
    Version 3 decomposition of ranking reversals (Young minus Established gaps).

    partisan:      s*m/c  vs  m/c              (both current-election only)
    intertemporal: R^O(λ=0) vs R^O(λ=1), s fixed (Democratic Investment Externality)
    combined:      R^C vs R^D                  (the Version 2 "paradox")

    ext (optional extensions) uses effective_groups(): mobility affects R^O
    for young voters, the ceiling affects established persistence, and the
    household multiplier affects R^D.
    """
    _validate_common(beta, horizon)
    ext = NO_EXTENSIONS if ext is None else ext
    eff = effective_groups(group_y, group_e, ext)
    young_org, group_y, group_e = eff["young_org"], eff["young_demo"], eff["established"]
    h = ext.household_multiplier
    raw_gap = (
        group_y.mobilization_effect / group_y.cost
        - group_e.mobilization_effect / group_e.cost
    )
    current_gap = current_election_roi(group_y) - current_election_roi(group_e)
    org0_gap = (
        organizational_roi(young_org, 0.0, beta, horizon)
        - organizational_roi(group_e, 0.0, beta, horizon)
    )
    org1_gap = (
        organizational_roi(young_org, 1.0, beta, horizon)
        - organizational_roi(group_e, 1.0, beta, horizon)
    )
    democratic_gap = (
        democratic_roi(group_y, beta, horizon, h)
        - democratic_roi(group_e, beta, horizon, h)
    )
    return {
        "raw_current_gap": raw_gap,
        "current_gap": current_gap,
        "org_gap_lambda0": org0_gap,
        "org_gap_lambda1": org1_gap,
        "democratic_gap": democratic_gap,
        "partisan_reversal": _flipped(current_gap, raw_gap),
        "intertemporal_reversal": _flipped(org0_gap, org1_gap),
        "combined_reversal": _flipped(current_gap, democratic_gap),
    }


def reversal_window(
    group_y: VoterGroup,
    group_e: VoterGroup,
    beta: float = 1.0,
    horizon: int = 4,
) -> Dict[str, object]:
    """
    Proposition 1 (analytic reversal window).

    Let x_g = s_g m_g / c_g, K_g = sum_{t=1}^{T} (beta rho_g)^t, S_g = 1 + K_g,
    and a = x_Y / x_E. Then R^O_g(λ) = x_g (1 + λ K_g), and

        λ = 0 prefers Established and λ = 1 prefers Young
        <=>  S_E / S_Y < a < 1.

    The crossover is λ* = (1 - a) / (a K_Y - K_E), valid only in [0, 1].
    Assumes future support equals current support (the model default).

    Returns a dict with a, the window bounds, whether a is inside, λ* (or
    None), the infinite-horizon lower bound, and a plain-English verdict.
    """
    group_y.validate()
    group_e.validate()
    _validate_common(beta, horizon)

    x_y = current_election_roi(group_y)
    x_e = current_election_roi(group_e)
    k_y = persistence_sum(group_y.persistence, beta, horizon)
    k_e = persistence_sum(group_e.persistence, beta, horizon)
    s_y, s_e = 1.0 + k_y, 1.0 + k_e
    lower = s_e / s_y

    if beta * group_y.persistence < 1 and beta * group_e.persistence < 1:
        lower_inf = (1 - beta * group_y.persistence) / (
            1 - beta * group_e.persistence
        )
    else:
        lower_inf = None

    out: Dict[str, object] = {
        "a": None,
        "lower_bound": lower,
        "upper_bound": 1.0,
        "lower_bound_infinite_horizon": lower_inf,
        "S_Y": s_y,
        "S_E": s_e,
        "K_Y": k_y,
        "K_E": k_e,
        "in_window": False,
        "lambda_star": None,
        "case": "",
        "verdict": "",
    }

    if x_e == 0:
        out["case"] = "degenerate"
        out["verdict"] = (
            "The established group's current-election ROI is zero, so the "
            "ratio a is undefined."
        )
        return out

    a = x_y / x_e
    out["a"] = a

    denom = a * k_y - k_e
    if not math.isclose(denom, 0.0, abs_tol=1e-15):
        lam = (1 - a) / denom
        if 0 <= lam <= 1:
            out["lambda_star"] = lam

    in_window = lower < a < 1
    out["in_window"] = in_window

    if in_window:
        out["case"] = "inside_window"
        out["verdict"] = (
            f"Inside the reversal window ({lower:.3f} < a = {a:.3f} < 1). "
            "A short-horizon organization (λ=0) prefers established voters, "
            "while a fully internalizing one (λ=1) prefers young voters; "
            f"the switch happens at λ* ≈ {out['lambda_star']:.3f}."
        )
    elif a >= 1:
        if a * s_y < s_e:
            out["case"] = "reverse_reversal"
            out["verdict"] = (
                f"Young voters win on current ROI (a = {a:.3f} ≥ 1), but "
                "established voters' larger persistence overturns that at "
                "λ=1. This is the opposite of the reversal the project studies."
            )
        else:
            out["case"] = "young_already_win"
            out["verdict"] = (
                f"Young voters already win (or tie) on current-election ROI "
                f"(a = {a:.3f} ≥ 1), so there's nothing for a longer horizon "
                "to reverse."
            )
    elif s_y <= s_e:
        out["case"] = "no_persistence_advantage"
        out["verdict"] = (
            f"Established voters win on current ROI (a = {a:.3f} < 1), and "
            "young voters have no persistence advantage (S_Y ≤ S_E), so the "
            "window is empty: no λ makes young voters the better investment."
        )
    else:
        out["case"] = "advantage_too_small"
        out["verdict"] = (
            f"Established voters win on current ROI (a = {a:.3f} < 1), and "
            "young voters' persistence advantage is too small to overturn "
            f"that even at λ=1: it would need a > S_E/S_Y = {lower:.3f}."
        )
    return out



# ---------------------------------------------------------------------------
# Optional extensions (Version 3; all OFF by default, scenario variables only)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Extensions:
    """
    Scenario extensions. Defaults reproduce the core model exactly.

    lost_contact_rate (mobility, μ): share of mobilized young voters the
        organization loses track of per election (moves, new addresses).
        The young group's effective internalization at election t is
        λ (1 - μ)^t, which is the same as using ρ_Y (1 - μ) in R^O only.
        R^D is unaffected: the participation still happens, the organization
        just doesn't capture it.
    household_multiplier (spillover, h >= 1): multiplier on the downstream
        term of the long-run benchmark R^D for both groups (household
        contagion; see Nickerson 2008 for the mechanism). R^O is unaffected.
    established_persistence_ceiling (ceiling): cap on established voters'
        marginal persistence, ρ_E_eff = min(ρ_E, ceiling). Applied after
        ρ_Y = min(ρ_E + Δ, 0.99) is formed, so it does not lower ρ_Y.
    """
    lost_contact_rate: float = 0.0
    household_multiplier: float = 1.0
    established_persistence_ceiling: Optional[float] = None

    def validate(self) -> None:
        if not 0 <= self.lost_contact_rate <= 1:
            raise ValueError("lost_contact_rate must be in [0, 1]")
        if self.household_multiplier < 1:
            raise ValueError("household_multiplier must be >= 1")
        c = self.established_persistence_ceiling
        if c is not None and not 0 <= c <= 1:
            raise ValueError("established_persistence_ceiling must be in [0, 1]")

    @property
    def active(self) -> bool:
        return (
            self.lost_contact_rate > 0
            or self.household_multiplier != 1
            or self.established_persistence_ceiling is not None
        )


NO_EXTENSIONS = Extensions()


def _with_persistence(group: VoterGroup, rho: float) -> VoterGroup:
    return VoterGroup(
        group.name, group.cost, group.mobilization_effect,
        group.support_probability, rho,
    )


def effective_groups(
    group_y: VoterGroup,
    group_e: VoterGroup,
    ext: Extensions = NO_EXTENSIONS,
) -> Dict[str, VoterGroup]:
    """
    Groups to use under the extensions:
      young_org   - young group for organizational ROI (mobility applied)
      young_demo  - young group for current / long-run ROI (unchanged)
      established - established group with the persistence ceiling applied
    """
    ext.validate()
    young_org = _with_persistence(
        group_y, group_y.persistence * (1 - ext.lost_contact_rate)
    )
    rho_e = group_e.persistence
    if ext.established_persistence_ceiling is not None:
        rho_e = min(rho_e, ext.established_persistence_ceiling)
    return {
        "young_org": young_org,
        "young_demo": group_y,
        "established": _with_persistence(group_e, rho_e),
    }
