"""
Regenerate the working-paper figures as PNGs in figures/.

    python scripts/make_figures.py                 # defaults below
    python scripts/make_figures.py --delta 0.3 --n 25000

Figures (all from Research Mode calibration unless noted):
  1. lambda_star_histogram.png      λ* distribution at the chosen Δ
  2. p_youth_preferred_vs_lambda.png P(youth org. ROI > general) vs λ
  3. rho_lambda_region_map.png      region where youth is preferred, ρ_Y vs λ
  4. reversal_rate_vs_delta.png     reversal and λ-crossover rates vs Δ

Δ is a SCENARIO VARIABLE, not an empirical estimate. All rates are
conditional on the model, not real-world probabilities.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model import VoterGroup, organizational_roi, youth_persistence  # noqa: E402
from research import get_parameter, research_mc_specs  # noqa: E402
from simulation import (  # noqa: E402
    run_monte_carlo,
    delta_sweep,
    first_appearance,
    youth_preferred_probability,
)

NOTE = "Δ is a scenario variable; rates are conditional on the model."


def research_point_groups(y_support: float, e_support: float, delta: float):
    """Point-estimate profiles exactly as Research Mode displays them."""
    y_eff = get_parameter("youth_canvass_effect")
    y_cpv = get_parameter("youth_canvass_cost_per_additional_vote")
    e_eff = get_parameter("general_canvass_effect")
    e_cost = get_parameter("general_canvass_contact_cost")
    pers = get_parameter("habit_multiplier")
    m_y = (float(y_eff["low"]) + float(y_eff["high"])) / 2
    c_y = m_y * (float(y_cpv["low"]) + float(y_cpv["high"])) / 2
    rho_e = (float(pers["low"]) + float(pers["high"])) / 2
    young = VoterGroup("Young / First-Time profile", c_y, m_y, y_support,
                       youth_persistence(rho_e, delta))
    est = VoterGroup("General / Established benchmark", float(e_cost["mean"]),
                     float(e_eff["mean"]), e_support, rho_e)
    return young, est


def footer(fig, text):
    fig.text(0.01, 0.01, text, fontsize=7, color="0.35", ha="left", va="bottom")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--delta", type=float, default=0.2,
                    help="Δ for figures 1-3 (default 0.2; Δ=0 gives an empty λ* histogram)")
    ap.add_argument("--beta", type=float, default=0.95)
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--young-support", type=float, default=0.55)
    ap.add_argument("--general-support", type=float, default=0.55)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--sweep-n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=ROOT / "figures")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    common = dict(
        young_cost_mode="cpv_derived",
        young_support=args.young_support,
        general_support=args.general_support,
        beta=args.beta,
        horizon=args.horizon,
        lambda_internalization=args.lam,
        seed=args.seed,
        **research_mc_specs(),
    )
    settings = (f"β={args.beta}, T={args.horizon}, s_Y={args.young_support}, "
                f"s_E={args.general_support}, seed={args.seed}")
    mc = run_monte_carlo(n=args.n, persistence_premium=args.delta, **common)
    written = []

    # 1. λ* histogram
    fig, ax = plt.subplots(figsize=(7, 4))
    lam_star = mc["lambda_star"].dropna()
    if len(lam_star):
        ax.hist(lam_star, bins=30, color="#4C72B0", edgecolor="white")
    else:
        ax.text(0.5, 0.5, "No λ* in [0,1] (expected when Δ = 0)",
                ha="center", va="center", transform=ax.transAxes)
    ax.set_xlim(0, 1)
    ax.set_xlabel("λ* (organizational crossover)")
    ax.set_ylabel("Simulation count")
    ax.set_title(f"Distribution of λ* at Δ = {args.delta:.2f} "
                 f"({len(lam_star):,} of {len(mc):,} runs cross)")
    footer(fig, f"{settings}, n={args.n}. {NOTE}")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    written.append(args.out / "lambda_star_histogram.png")
    fig.savefig(written[-1], dpi=200)
    plt.close(fig)

    # 2. P(youth preferred) vs λ, at Δ=0 and the chosen Δ
    fig, ax = plt.subplots(figsize=(7, 4))
    lams = np.linspace(0, 1, 101)
    mc0 = run_monte_carlo(n=args.n, persistence_premium=0.0, **common)
    for res, label, style in [(mc0, "Δ = 0", "--"), (mc, f"Δ = {args.delta:.2f}", "-")]:
        curve = youth_preferred_probability(res, lams)
        ax.plot(curve["lambda"], curve["probability"], style, label=label)
    ax.set_xlabel("λ (organizational internalization)")
    ax.set_ylabel("P(youth org. ROI > general)")
    ax.set_ylim(0, 1.02)
    ax.set_title("Probability the youth profile is preferred, by λ")
    ax.legend(frameon=False)
    footer(fig, f"{settings}, n={args.n}. {NOTE}")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    written.append(args.out / "p_youth_preferred_vs_lambda.png")
    fig.savefig(written[-1], dpi=200)
    plt.close(fig)

    # 3. ρ_Y vs λ region map (point estimates; established ρ fixed at midpoint)
    young, est = research_point_groups(args.young_support, args.general_support, args.delta)
    grid = np.linspace(0, 1, 101)
    rho_grid = np.linspace(0, 0.99, 100)
    region = np.zeros((len(rho_grid), len(grid)))
    for i, rho in enumerate(rho_grid):
        y = VoterGroup(young.name, young.cost, young.mobilization_effect,
                       young.support_probability, float(rho))
        for j, lam in enumerate(grid):
            region[i, j] = organizational_roi(y, lam, args.beta, args.horizon) > \
                organizational_roi(est, lam, args.beta, args.horizon)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.imshow(region, origin="lower", aspect="auto", extent=[0, 1, 0, 0.99],
              cmap="Greys", vmin=0, vmax=1.6)
    ax.axhline(est.persistence, color="#C44E52", lw=1, ls="--",
               label=f"ρ_E = {est.persistence:.3f}")
    ax.set_xlabel("λ (organizational internalization)")
    ax.set_ylabel("Youth persistence ρ_Y")
    ax.set_title("Where the youth profile has higher organizational ROI (shaded)")
    if region.all() or not region.any():
        x_y = young.support_probability * young.mobilization_effect / young.cost
        x_e = est.support_probability * est.mobilization_effect / est.cost
        who = "Youth" if region.all() else "Established"
        ax.text(0.5, 0.55,
                f"{who} profile preferred everywhere:\n"
                f"a = x_Y / x_E = {x_y / x_e:.2f} at these point estimates"
                + ("\n(young voters already win on current ROI)" if region.all() else ""),
                ha="center", va="center", transform=ax.transAxes,
                bbox=dict(facecolor="white", edgecolor="0.6"))
    ax.legend(frameon=False, loc="upper right")
    footer(fig, f"Research Mode point estimates, {settings}. Sensitivity surface, "
                "not an empirical claim about ρ_Y.")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    written.append(args.out / "rho_lambda_region_map.png")
    fig.savefig(written[-1], dpi=200)
    plt.close(fig)

    # 4. reversal rates vs Δ
    deltas = np.linspace(0, 0.5, 21)
    sweep = delta_sweep(deltas, n=args.sweep_n, **common)
    appear = first_appearance(sweep, "lambda_crossing_rate")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(sweep["delta"], sweep["intertemporal_reversal_rate"], "-o", ms=3,
            label="Intertemporal reversal = λ-crossover rate")
    ax.plot(sweep["delta"], sweep["combined_reversal_rate"], "--",
            label="Combined reversal (R^C vs R^D)")
    ax.plot(sweep["delta"], sweep["partisan_reversal_rate"], ":",
            label="Partisan reversal")
    ax.set_xlabel("Δ (youth persistence premium, scenario variable)")
    ax.set_ylabel("Share of Monte Carlo runs")
    title = ("Paradox first appears at Δ ≈ %.3f" % appear) if appear is not None \
        else "Paradox does not appear for Δ in [0, 0.5]"
    ax.set_title(title)
    ax.legend(frameon=False)
    footer(fig, f"{settings}, n={args.sweep_n} per Δ (same seed). {NOTE}")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    written.append(args.out / "reversal_rate_vs_delta.png")
    fig.savefig(written[-1], dpi=200)
    plt.close(fig)

    for p in written:
        print(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p)


if __name__ == "__main__":
    main()
