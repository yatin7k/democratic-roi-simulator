from __future__ import annotations

import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from model import (
    VoterGroup,
    current_election_roi,
    democratic_roi,
    organizational_roi,
    compare_groups,
    exact_lambda_threshold,
    roi_curve,
    youth_persistence,
    reversal_decomposition,
    reversal_window,
    Extensions,
    effective_groups,
)
from research import (
    load_sources,
    load_parameters,
    source_for_parameter,
    context_sources_for_parameter,
    research_mc_specs_adjusted,
    cpi_adjustment_status,
    cpi_factor,
    load_cpi,
)
from simulation import (
    run_monte_carlo,
    summarize_mc,
    delta_sweep,
    first_appearance,
    youth_preferred_probability,
)


DELTA_GRID = tuple(float(x) for x in np.linspace(0.0, 0.5, 21))


@st.cache_data(show_spinner=False)
def cached_delta_sweep(
    young_support, general_support, beta, horizon, lam, n, seed,
    cost_year=None, ext_args=(0.0, 1.0, None), deltas=DELTA_GRID,
):
    return delta_sweep(
        deltas,
        young_cost_mode="cpv_derived",
        young_support=young_support,
        general_support=general_support,
        beta=beta,
        horizon=horizon,
        lambda_internalization=lam,
        n=n,
        seed=seed,
        lost_contact_rate=ext_args[0],
        household_multiplier=ext_args[1],
        established_persistence_ceiling=ext_args[2],
        **research_mc_specs_adjusted(cost_year),
    )


st.set_page_config(
    page_title="The Democratic ROI Paradox",
    page_icon="🗳️",
    layout="wide",
)


# ---------------------------------------------------------
# Shareable scenarios (URL query parameters)
# ---------------------------------------------------------

MODE_LABELS = {
    "illustrative": "Illustrative Mode",
    "research": "Literature-Calibrated Research Mode",
}
MODE_CODES = {v: k for k, v in MODE_LABELS.items()}

# session_state key -> (query-param name, type, min, max, default)
SCENARIO_FIELDS = {
    "beta": ("beta", float, 0.0, 1.0, 0.95),
    "horizon": ("T", int, 0, 10, 4),
    "lam_custom": ("lam", float, 0.0, 1.0, 0.50),
    "y_support": ("ys", float, 0.0, 100.0, 55.0),
    "e_support": ("es", float, 0.0, 100.0, 55.0),
    "delta": ("delta", float, 0.0, 0.5, 0.0),
    "seed": ("seed", int, 0, 2**31 - 1, 42),
}


def _parse_qp(raw, kind, lo, hi):
    try:
        val = kind(float(raw)) if kind is int else kind(raw)
    except (TypeError, ValueError):
        return None
    return min(max(val, lo), hi)


def init_state_from_query_params():
    """Seed widget state from the URL once per session (invalid values ignored)."""
    if "_qp_loaded" in st.session_state:
        return
    qp = st.query_params
    st.session_state["mode"] = MODE_LABELS.get(
        qp.get("mode", ""), "Illustrative Mode"
    )
    st.session_state["scenario"] = "Custom λ"
    for key, (name, kind, lo, hi, default) in SCENARIO_FIELDS.items():
        parsed = _parse_qp(qp.get(name), kind, lo, hi) if name in qp else None
        st.session_state[key] = default if parsed is None else parsed
    st.session_state["_qp_loaded"] = True


init_state_from_query_params()
# Keep values of widgets that are not rendered on every run (e.g. Δ and the
# seed exist only in Research Mode) so they survive mode switches.
for _key in ("scenario", *SCENARIO_FIELDS):
    if _key in st.session_state:
        st.session_state[_key] = st.session_state[_key]


def write_scenario_to_url(mode_label, lam_value):
    params = {
        "mode": MODE_CODES[mode_label],
        "beta": f"{st.session_state['beta']:.2f}",
        "T": str(int(st.session_state["horizon"])),
        "lam": f"{lam_value:.2f}",
        "ys": f"{st.session_state['y_support']:.0f}",
        "es": f"{st.session_state['e_support']:.0f}",
        "delta": f"{st.session_state['delta']:.2f}",
        "seed": str(int(st.session_state["seed"])),
    }
    st.query_params.from_dict(params)
    return params


# ---------------------------------------------------------
# Utilities
# ---------------------------------------------------------

def make_group(name, cost, effect_pct, support_pct, persistence_pct):
    return VoterGroup(
        name=name,
        cost=float(cost),
        mobilization_effect=float(effect_pct) / 100.0,
        support_probability=float(support_pct) / 100.0,
        persistence=float(persistence_pct) / 100.0,
    )


def research_parameter(parameter_id: str) -> dict:
    df = load_parameters()
    row = df[df["parameter_id"] == parameter_id]
    if row.empty:
        raise KeyError(parameter_id)
    return row.iloc[0].to_dict()


def render_source_expander(parameter_id: str):
    joined = source_for_parameter(parameter_id)
    if joined.empty:
        return

    row = joined.iloc[0]

    parameter_limitation = row.get(
        "limitation_parameter",
        row.get("limitation", "Not specified.")
    )
    source_limitation = row.get(
        "limitation_source",
        None
    )

    with st.expander(f"Source & assumptions — {row['display_name']}"):
        st.markdown(f"**Source:** {row['citation']}")
        st.markdown(f"**Context:** {row['context']}")
        st.markdown(f"**Model use:** {row['model_use']}")
        st.markdown(f"**Parameter limitation:** {parameter_limitation}")
        if source_limitation is not None and str(source_limitation) != "nan":
            st.markdown(f"**Study limitation:** {source_limitation}")
        st.markdown(f"**URL:** {row['url']}")


REVERSAL_EXPLANATIONS = {
    "partisan": (
        "**Partisan reversal** — ranking by current-election ROI *with* "
        "support (s·m/c) differs from ranking by raw turnout per dollar "
        "(m/c). This is partisan selectivity: it comes only from the "
        "support probabilities, not from the future."
    ),
    "intertemporal": (
        "**Intertemporal reversal (the Democratic Investment Externality)** "
        "— an organization that ignores the future (λ=0) and one that fully "
        "internalizes it (λ=1) rank the groups differently, with support s "
        "held fixed. This is the mechanism the project is about; it requires "
        "the groups to differ in persistence."
    ),
    "combined": (
        "**Combined reversal** — the Version 2 comparison of current-election "
        "ROI R^C (includes s) against long-run participation ROI R^D (excludes "
        "s). Kept for continuity; it mixes the partisan and intertemporal "
        "channels."
    ),
}


def render_reversal_explanations():
    for key in ("partisan", "intertemporal", "combined"):
        st.markdown("- " + REVERSAL_EXPLANATIONS[key])


def render_reversal_window(window: dict):
    st.markdown("#### Analytic reversal window (Proposition 1)")
    a_val = window["a"]
    w1, w2, w3 = st.columns(3)
    w1.metric(
        "a = (s_Y m_Y / c_Y) / (s_E m_E / c_E)",
        "undefined" if a_val is None else f"{a_val:.3f}",
    )
    w2.metric(
        "Window S_E/S_Y < a < 1",
        f"({window['lower_bound']:.3f}, 1)",
    )
    w3.metric(
        "Inside window?",
        "Yes" if window["in_window"] else "No",
    )
    if window["in_window"]:
        st.success(window["verdict"])
    else:
        st.info(window["verdict"])
    inf_lb = window["lower_bound_infinite_horizon"]
    st.caption(
        f"S_Y = {window['S_Y']:.3f}, S_E = {window['S_E']:.3f} (current + "
        "discounted future multipliers). "
        + (
            f"Infinite-horizon lower bound (1 − βρ_Y)/(1 − βρ_E) = {inf_lb:.3f}. "
            if inf_lb is not None
            else ""
        )
        + "a < 1 means established voters win on current ROI; a > S_E/S_Y "
        "means young voters win once the future is fully counted."
    )


def render_context_sources(parameter_id: str):
    ctx = context_sources_for_parameter(parameter_id)
    if ctx.empty:
        return
    param = load_parameters().set_index("parameter_id").loc[parameter_id]
    with st.expander(
        f"Context sources (not calibration) — {param['display_name']}"
    ):
        st.markdown(f"**Model use:** {param['model_use']}")
        st.markdown(f"**Limitation:** {param['limitation']}")
        for _, s in ctx.iterrows():
            st.markdown(
                f"- **{s['source_id']}** — {s['citation']}  \n"
                f"  *Key result:* {s['key_result']}  \n"
                f"  *Limitation:* {s['limitation']}"
            )


def org_scenario_ui():
    scenario = st.sidebar.selectbox(
        "Organizational scenario",
        [
            "Custom λ",
            "Short-horizon candidate-centered scenario",
            "Intermediate internalization scenario",
            "High-internalization durable-organization scenario",
        ],
        key="scenario",
        help=(
            "These λ presets are analytical scenarios, not empirical "
            "estimates of real organization types."
        ),
    )

    if scenario == "Custom λ":
        lam = st.sidebar.slider(
            "λ — organizational internalization",
            0.0, 1.0, step=0.01, key="lam_custom",
        )
    elif scenario == "Short-horizon candidate-centered scenario":
        lam = 0.15
        st.sidebar.caption("Analytical preset: λ = 0.15")
    elif scenario == "Intermediate internalization scenario":
        lam = 0.50
        st.sidebar.caption("Analytical preset: λ = 0.50")
    else:
        lam = 0.85
        st.sidebar.caption("Analytical preset: λ = 0.85")

    st.sidebar.caption(
        "λ has not been empirically estimated here. Presets are "
        "theoretical sensitivity scenarios only."
    )
    return scenario, lam


def results_sentence(comparison, threshold, lam, y_org, e_org):
    paradox = comparison["democratic_roi_paradox"]

    if paradox:
        first = (
            "Under the selected assumptions, the current-election and "
            "long-run participation objectives rank the two profiles differently."
        )
    else:
        first = (
            "Under the selected assumptions, the current-election and "
            "long-run participation objectives do not produce a ranking reversal."
        )

    org_winner = (
        "Young / First-Time profile"
        if y_org > e_org
        else "General / Established benchmark"
        if e_org > y_org
        else "Neither profile (tie)"
    )

    second = (
        f"At λ={lam:.2f}, the organization-specific model prefers "
        f"**{org_winner}**."
    )

    if threshold is None:
        third = (
            "No organizational λ crossover occurs inside [0,1] under "
            "these point assumptions."
        )
    else:
        third = (
            f"The point-estimate organizational crossover is "
            f"λ* ≈ **{threshold:.3f}**."
        )

    return first + " " + second + " " + third


# ---------------------------------------------------------
# Header
# ---------------------------------------------------------

# ---------------------------------------------------------
# Home Page
# ---------------------------------------------------------

st.title("The Democratic ROI Paradox")

st.markdown(
    "**An interactive model of short-run electoral incentives "
    "and long-run democratic participation**"
)

st.caption(
    "Yatin Karri · VCU Political Science · Independent Research Prototype · "
    "Version 3"
)

st.divider()

st.markdown("### Research Question")

st.markdown(
    """
**When can a political organization rationally prefer one voter-mobilization
investment in the current election even though a different investment would
generate more democratic participation over time?**

This project develops a formal model of voter-mobilization allocation under
competing objectives. It compares immediate candidate-specific electoral
returns with a long-run participation benchmark and asks how organizational
time horizons can alter the preferred allocation of mobilization resources.
"""
)

st.divider()

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("#### Current-Election ROI")
    st.markdown(
        """
        Measures expected **candidate-specific electoral return per dollar**
        from mobilization in the present election.
        """
    )

with col2:
    st.markdown("#### Long-Run Participation ROI")
    st.markdown(
        """
        Measures expected **democratic participation generated per dollar**
        across the current and future elections.
        """
    )

with col3:
    st.markdown("#### Organizational ROI")
    st.markdown(
        """
        Introduces **λ**, an internalization parameter governing how much
        future electoral value an organization weighs in present decisions.
        """
    )

st.divider()

st.markdown("### Working Hypothesis")

st.markdown(
    """
The model investigates whether an intertemporal incentive problem can arise
when the actor paying the present cost of voter mobilization does not fully
internalize its downstream electoral value.

I call this potential mechanism the **Democratic Investment Externality**.

A **Democratic ROI Paradox** occurs when the voter profile preferred under
the current-election objective differs from the profile preferred under the
long-run democratic-participation objective.
"""
)

st.info(
    """
**Important interpretation:** The simulator does not establish that campaigns
systematically underinvest in young voters. It identifies the assumptions and
empirical conditions under which such a ranking reversal can occur. Research
Mode currently compares literature-calibrated study profiles rather than a
causally identified young-versus-established-voter experiment.
"""
)

st.markdown("### Explore the Model")

mode = st.radio(
    "Choose a model mode:",
    [
        "Illustrative Mode",
        "Literature-Calibrated Research Mode",
    ],
    key="mode",
    horizontal=True,
    help=(
        "Illustrative Mode allows unrestricted scenario exploration. "
        "Research Mode uses literature-based parameter ranges where available."
    ),
)

if mode == "Illustrative Mode":
    st.warning(
        """
        **Illustrative Mode:** Parameters are user-selected assumptions.
        Outputs from this mode should not be interpreted as empirical findings.
        """
    )
else:
    st.success(
        """
        **Research Mode:** Empirical inputs are calibrated from cited research
        where possible. The Sources and Methodology tabs document the
        calibration, assumptions, and limitations.
        """
    )
    st.info(
        "Research Mode uses verified literature-based inputs where possible. "
        "It is still exploratory: the two profiles come from different studies "
        "and are NOT a clean causal age comparison."
    )
    st.warning(
        r"""
**Cost-calibration caution.** The two cost inputs come from different
studies, years and cost definitions. The youth cost is derived from a
cost *per additional vote* in a 2006 practitioner synthesis (dollar year
not yet verified), multiplied by the youth turnout effect. The general
benchmark cost is an approximate cost *per contact* from the 1998 New Haven
experiment. These are not like-for-like.

As calibrated, **young voters are the cheaper current investment**
(median ≈ \$1.06 vs. \$1.50 per contact) and win on current-election ROI in
most Monte Carlo runs. So **H1 (campaigns under-invest in young voters) is
not supported by these cost inputs alone.** Any intertemporal reversal here
depends on the scenario variable Δ and on the minority of draws in which
established voters win on current ROI.
"""
    )


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------

st.sidebar.header("Global model settings")

beta = st.sidebar.slider(
    "β — discount factor",
    0.0, 1.0, step=0.01, key="beta",
)

horizon = st.sidebar.slider(
    "T — future elections",
    0, 10, step=1, key="horizon",
)

scenario_name, lam = org_scenario_ui()
delta = 0.0  # youth persistence premium; set in Research Mode
cost_year = None  # common dollar year for costs; set in Research Mode

st.sidebar.divider()

if mode == "Illustrative Mode":
    st.sidebar.header("Young / First-Time Voters")

    y_cost = st.sidebar.number_input(
        "Young cost/contact ($)",
        min_value=0.01,
        value=5.00,
        step=0.25,
    )
    y_effect = st.sidebar.slider(
        "Young immediate turnout effect (%)",
        0.0, 20.0, 3.0, 0.1,
    )
    y_support = st.sidebar.slider(
        "Young support probability (%)",
        0.0, 100.0, step=1.0, key="y_support",
    )
    y_persistence = st.sidebar.slider(
        "Young persistence ρ (%)",
        0.0, 100.0, 60.0, 1.0,
    )

    st.sidebar.divider()
    st.sidebar.header("Established Voters")

    e_cost = st.sidebar.number_input(
        "Established cost/contact ($)",
        min_value=0.01,
        value=5.00,
        step=0.25,
    )
    e_effect = st.sidebar.slider(
        "Established immediate turnout effect (%)",
        0.0, 20.0, 5.0, 0.1,
    )
    e_support = st.sidebar.slider(
        "Established support probability (%)",
        0.0, 100.0, step=1.0, key="e_support",
    )
    e_persistence = st.sidebar.slider(
        "Established persistence ρ (%)",
        0.0, 100.0, 15.0, 1.0,
    )

else:
    st.sidebar.header("Research-mode scenario inputs")

    y_support = st.sidebar.slider(
        "Youth-profile support probability (%)",
        0.0, 100.0, step=1.0, key="y_support",
        help="Scenario variable; not estimated by the cited GOTV studies.",
    )
    e_support = st.sidebar.slider(
        "General-benchmark support probability (%)",
        0.0, 100.0, step=1.0, key="e_support",
        help="Scenario variable; not estimated by the cited GOTV studies.",
    )

    # Point values for deterministic display use midpoints / means.
    y_eff_row = research_parameter("youth_canvass_effect")
    y_cpv_row = research_parameter("youth_canvass_cost_per_additional_vote")
    e_eff_row = research_parameter("general_canvass_effect")
    e_cost_row = research_parameter("general_canvass_contact_cost")
    pers_row = research_parameter("habit_multiplier")

    y_effect = 100 * (
        float(y_eff_row["mean"])
        if not pd.isna(y_eff_row["mean"])
        else (float(y_eff_row["low"]) + float(y_eff_row["high"])) / 2
    )
    y_cpv_mid = (
        float(y_cpv_row["low"]) + float(y_cpv_row["high"])
    ) / 2
    y_cost = (y_effect / 100.0) * y_cpv_mid

    e_effect = 100 * float(e_eff_row["mean"])
    e_cost = float(e_cost_row["mean"])

    st.sidebar.divider()
    st.sidebar.subheader("Youth persistence premium")
    delta = st.sidebar.slider(
        "Δ — youth persistence premium (SCENARIO VARIABLE)",
        0.0, 0.5, step=0.01, key="delta",
        help=(
            "SCENARIO VARIABLE, not an empirical estimate. Sets "
            "ρ_Y = min(ρ_E + Δ, 0.99). Δ = 0 means young and established "
            "voters have the same persistence, in which case the time "
            "horizon and λ can never change which group ranks first."
        ),
    )
    st.sidebar.caption(
        "Δ is a **scenario variable**, not an estimate. No cited study "
        "reports a youth-minus-established persistence gap in these units."
    )

    persistence_mid = (
        float(pers_row["low"]) + float(pers_row["high"])
    ) / 2
    e_persistence = 100 * persistence_mid
    y_persistence = 100 * youth_persistence(persistence_mid, delta)

    st.sidebar.divider()
    st.sidebar.subheader("Cost comparability")
    cpi_years = load_cpi()["year"].astype(int).tolist()
    target_default = max(cpi_years)
    cpi_ready, cpi_problems = cpi_adjustment_status(target_default)
    adjust_costs = st.sidebar.toggle(
        "Adjust costs to a common dollar year",
        value=False,
        disabled=not cpi_ready,
        help=(
            "Rescales both cost inputs by official BLS CPI-U annual averages "
            "(data/cpi.csv). Only available once every cost input has a "
            "verified dollar year. CPI adjustment does not fix the different "
            "cost definitions."
        ),
    )
    if not cpi_ready:
        st.sidebar.caption(
            "Disabled: " + " ".join(cpi_problems)
            + " Fill in a verified `dollar_year` in data/parameters.csv to "
            "enable it."
        )
    elif adjust_costs:
        cost_year = st.sidebar.selectbox(
            "Target dollar year", cpi_years[::-1], index=0
        )
        y_cost *= cpi_factor(
            "youth_canvass_cost_per_additional_vote", cost_year
        )
        e_cost *= cpi_factor("general_canvass_contact_cost", cost_year)
        st.sidebar.caption(f"Costs shown in {cost_year} dollars (CPI-U).")

    st.sidebar.caption(
        "Point display uses literature midpoints/means. Monte Carlo "
        "uses the stored distributions instead."
    )


young_name = (
    "Young / First-Time profile"
    if mode == "Literature-Calibrated Research Mode"
    else "Young / First-Time Voters"
)
established_name = (
    "General / Established benchmark"
    if mode == "Literature-Calibrated Research Mode"
    else "Established Voters"
)

# ---------------------------------------------------------
# Advanced extensions (all OFF by default; scenario variables)
# ---------------------------------------------------------

with st.sidebar.expander("Advanced extensions (scenario variables, off by default)"):
    st.caption(
        "Optional robustness extensions. Each is a **scenario variable**, "
        "not an empirical estimate, and none is on unless you tick it."
    )
    use_mobility = st.checkbox("Mobility: lost contact with young voters")
    lost_contact = 0.0
    if use_mobility:
        lost_contact = st.slider(
            "μ — per-election lost-contact rate (young voters)",
            0.0, 0.5, 0.10, 0.01,
            help=(
                "Effective λ for young voters at election t is λ(1−μ)^t: the "
                "organization loses track of a share μ of them each election. "
                "Affects organizational ROI only."
            ),
        )
    use_spillover = st.checkbox("Spillover: household multiplier on R^D")
    household = 1.0
    if use_spillover:
        household = st.slider(
            "h — household multiplier on downstream participation",
            1.0, 2.0, 1.0, 0.05,
            help=(
                "Multiplies the future-participation term of the long-run "
                "benchmark R^D for both groups. Mechanism: household "
                "contagion (Nickerson 2008, APSR). No value is taken from "
                "that paper; h = 1 means no spillover."
            ),
        )
    use_ceiling = st.checkbox("Ceiling: cap established voters' persistence")
    ceiling = None
    if use_ceiling:
        ceiling = st.slider(
            "Ceiling on established voters' marginal persistence ρ_E",
            0.0, 1.0, 0.05, 0.01,
            help=(
                "ρ_E,eff = min(ρ_E, ceiling): already-habitual voters gain "
                "little extra habit from one more contact. Applied after "
                "ρ_Y = min(ρ_E + Δ, 0.99) is formed."
            ),
        )
ext = Extensions(lost_contact, household, ceiling)

young = make_group(
    young_name,
    y_cost,
    y_effect,
    y_support,
    y_persistence,
)
established = make_group(
    established_name,
    e_cost,
    e_effect,
    e_support,
    e_persistence,
)


# ---------------------------------------------------------
# Core outputs
# ---------------------------------------------------------

# Extensions: mobility changes young voters' R^O persistence; the ceiling
# changes established persistence everywhere; spillover scales R^D's future term.
_eff = effective_groups(young, established, ext)
young_org = _eff["young_org"]
established = _eff["established"]
h_mult = ext.household_multiplier

comparison = compare_groups(young, established, beta, horizon, h_mult)
decomposition = reversal_decomposition(young, established, beta, horizon, ext)
window = reversal_window(young_org, established, beta, horizon)
threshold = exact_lambda_threshold(young_org, established, beta, horizon)

y_current = current_election_roi(young)
e_current = current_election_roi(established)
y_demo = democratic_roi(young, beta, horizon, h_mult)
e_demo = democratic_roi(established, beta, horizon, h_mult)
y_org = organizational_roi(young_org, lam, beta, horizon)
e_org = organizational_roi(established, lam, beta, horizon)

if ext.active:
    active = []
    if ext.lost_contact_rate > 0:
        active.append(f"mobility μ = {ext.lost_contact_rate:.2f}")
    if ext.household_multiplier != 1:
        active.append(f"spillover h = {ext.household_multiplier:.2f}")
    if ext.established_persistence_ceiling is not None:
        active.append(
            f"ceiling on ρ_E = {ext.established_persistence_ceiling:.2f}"
        )
    st.warning(
        "**Advanced extensions active (scenario variables):** "
        + ", ".join(active)
        + ". Results below are not the core model."
    )


tabs = st.tabs(
    [
        "Results",
        "Simulator",
        "λ Threshold",
        "Monte Carlo",
        "Sensitivity",
        "Sources",
        "Methodology",
        "About",
    ]
)


# ---------------------------------------------------------
# Results
# ---------------------------------------------------------

with tabs[0]:
    st.subheader("Results Summary")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Current-election preference",
        comparison["current_winner"],
    )
    c2.metric(
        "Long-run participation preference",
        comparison["democratic_winner"],
    )
    c3.metric(
        "Combined reversal (R^C vs R^D)",
        "Detected"
        if comparison["democratic_roi_paradox"]
        else "Not detected",
    )

    d1, d2 = st.columns(2)
    d1.metric(
        "Partisan reversal",
        "Yes" if decomposition["partisan_reversal"] else "No",
    )
    d2.metric(
        "Intertemporal reversal (λ=0 vs λ=1)",
        "Yes" if decomposition["intertemporal_reversal"] else "No",
    )

    st.markdown(
        results_sentence(
            comparison, threshold, lam, y_org, e_org
        )
    )

    render_reversal_window(window)

    if mode == "Literature-Calibrated Research Mode":
        st.warning(
            "Interpret this as a literature-calibrated comparison of two "
            "study profiles, not evidence that age itself causes the ROI gap. "
            "The cited studies differ in campaign, place, year, and design."
        )

    summary_df = pd.DataFrame(
        {
            "Profile": [young.name, established.name],
            "Current-election ROI": [y_current, e_current],
            "Long-run democratic ROI": [y_demo, e_demo],
            f"Organizational ROI (λ={lam:.2f})": [y_org, e_org],
        }
    )
    st.dataframe(
        summary_df,
        use_container_width=True,
        hide_index=True,
    )


# ---------------------------------------------------------
# Simulator
# ---------------------------------------------------------

with tabs[1]:
    st.subheader("Point-Estimate Simulator")

    point_df = pd.DataFrame(
        {
            young.name: [y_current, y_demo, y_org],
            established.name: [e_current, e_demo, e_org],
        },
        index=[
            "Current-election ROI",
            "Long-run democratic ROI",
            f"Organizational ROI at λ={lam:.2f}",
        ],
    )
    st.bar_chart(point_df)

    st.caption(
        "Point estimates summarize one selected scenario. Research Mode "
        "should be interpreted together with Monte Carlo uncertainty."
    )

    st.subheader("Which kind of ranking reversal (if any)?")
    reversal_df = pd.DataFrame(
        {
            "Reversal type": [
                "Partisan: s·m/c vs m/c",
                "Intertemporal: R^O(λ=0) vs R^O(λ=1)",
                "Combined: R^C vs R^D",
            ],
            "Gap A (Young − Established)": [
                decomposition["current_gap"],
                decomposition["org_gap_lambda0"],
                decomposition["current_gap"],
            ],
            "Gap B (Young − Established)": [
                decomposition["raw_current_gap"],
                decomposition["org_gap_lambda1"],
                decomposition["democratic_gap"],
            ],
            "Reversal?": [
                "Yes" if decomposition["partisan_reversal"] else "No",
                "Yes" if decomposition["intertemporal_reversal"] else "No",
                "Yes" if decomposition["combined_reversal"] else "No",
            ],
        }
    )
    st.dataframe(reversal_df, hide_index=True, use_container_width=True)
    render_reversal_explanations()

    if mode == "Literature-Calibrated Research Mode":
        st.subheader("Research-mode inputs used for point display")
        inputs = pd.DataFrame(
            {
                "Quantity": [
                    "Youth effect",
                    "Youth derived cost/contact",
                    "General effect",
                    "General contact cost",
                    "Established persistence ρ_E (evidence-band midpoint)",
                    "Youth persistence ρ_Y = min(ρ_E + Δ, 0.99)",
                    "Δ — youth persistence premium (scenario)",
                ],
                "Value": [
                    f"{y_effect:.2f} percentage points",
                    f"${y_cost:.2f}",
                    f"{e_effect:.2f} percentage points",
                    f"${e_cost:.2f}",
                    f"{e_persistence:.2f}%",
                    f"{y_persistence:.2f}%",
                    f"{delta:.2f}",
                ],
            }
        )
        st.dataframe(inputs, hide_index=True, use_container_width=True)

        st.subheader("Cost and effect definitions (comparability check)")
        basis = load_parameters()[
            ["parameter_id", "display_name", "source_id",
             "dollar_year", "cost_definition"]
        ]
        basis = basis[basis["cost_definition"].astype(str) != "n/a"]
        st.dataframe(basis, hide_index=True, use_container_width=True)
        st.caption(
            "'TODO: verify' marks fields not yet confirmed from the source "
            "itself. The youth cost is per additional vote (converted to per "
            "contact using the youth effect); the general cost is per contact. "
            + (
                f"Costs above are in {cost_year} dollars (CPI-U)."
                if cost_year is not None
                else "Costs above are unadjusted, in each study's own dollars."
            )
        )

        st.subheader("Parameter source audit")
        render_source_expander("youth_canvass_effect")
        render_source_expander("youth_canvass_cost_per_additional_vote")
        render_source_expander("general_canvass_effect")
        render_source_expander("general_canvass_contact_cost")
        render_source_expander("habit_multiplier")
        render_context_sources("youth_persistence_premium")


# ---------------------------------------------------------
# Lambda threshold
# ---------------------------------------------------------

with tabs[2]:
    st.subheader("Organizational ROI as λ Changes")

    lambdas = np.linspace(0, 1, 201)
    curve = pd.DataFrame(
        {
            "λ": lambdas,
            young.name: roi_curve(
                young_org, lambdas.tolist(), beta, horizon
            ),
            established.name: roi_curve(
                established, lambdas.tolist(), beta, horizon
            ),
        }
    ).set_index("λ")

    st.line_chart(curve)

    if threshold is None:
        st.info(
            "No point-estimate λ crossover occurs inside [0,1]."
        )
    else:
        st.success(
            f"Point-estimate crossover: λ* ≈ {threshold:.4f}"
        )

    render_reversal_window(window)

    st.caption(
        "λ is a theoretical internalization parameter. The organization "
        "scenario presets are analytical aids, not estimated real-world λ values."
    )


# ---------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------

with tabs[3]:
    st.subheader("Monte Carlo Uncertainty Analysis")

    if mode != "Literature-Calibrated Research Mode":
        st.info(
            "Switch to Literature-Calibrated Research Mode to run the "
            "source-based Monte Carlo analysis."
        )
    else:
        n_sims = st.select_slider(
            "Number of simulations",
            options=[1000, 5000, 10000, 25000],
            value=10000,
        )
        seed = st.number_input(
            "Random seed",
            min_value=0,
            step=1,
            key="seed",
        )

        with st.spinner("Running Monte Carlo simulations..."):
            mc = run_monte_carlo(
                young_cost_mode="cpv_derived",
                persistence_premium=delta,
                lost_contact_rate=ext.lost_contact_rate,
                household_multiplier=ext.household_multiplier,
                established_persistence_ceiling=ext.established_persistence_ceiling,
                **research_mc_specs_adjusted(cost_year),
                young_support=y_support / 100.0,
                general_support=e_support / 100.0,
                beta=beta,
                horizon=horizon,
                lambda_internalization=lam,
                n=int(n_sims),
                seed=int(seed),
            )
            sm = summarize_mc(mc)

        st.markdown("**Ranking reversals, decomposed**")
        a, b, c = st.columns(3)
        a.metric(
            "Partisan reversal rate",
            f"{100*sm['partisan_reversal_rate']:.1f}%",
        )
        b.metric(
            "Intertemporal reversal rate",
            f"{100*sm['intertemporal_reversal_rate']:.1f}%",
        )
        c.metric(
            "Combined reversal rate (R^C vs R^D)",
            f"{100*sm['combined_reversal_rate']:.1f}%",
        )
        with st.expander("What do the three reversal rates mean?"):
            render_reversal_explanations()

        a, b, c = st.columns(3)
        a.metric(
            "P(Youth wins on current-election ROI)",
            f"{100*sm['young_current_preferred_rate']:.1f}%",
        )
        b.metric(
            f"P(Youth profile preferred at λ={lam:.2f})",
            f"{100*sm['young_org_preferred_rate']:.1f}%",
        )
        c.metric(
            "Runs with λ crossover in [0,1]",
            f"{100*sm['lambda_crossing_rate']:.1f}%",
        )
        st.caption(
            "A λ crossover inside [0,1] happens exactly when the λ=0 and λ=1 "
            "rankings differ (organizational ROI is a straight line in λ), so "
            "the λ-crossover rate equals the intertemporal reversal rate."
        )

        if not math.isnan(sm["lambda_median"]):
            st.markdown(
                f"Conditional on a crossover occurring, median "
                f"λ* = **{sm['lambda_median']:.3f}**, with a "
                f"10th–90th percentile interval of "
                f"**[{sm['lambda_p10']:.3f}, {sm['lambda_p90']:.3f}]**."
            )
        else:
            st.markdown(
                "No valid λ* values occurred in these simulations."
            )

        st.warning(
            "These percentages describe uncertainty inside this model and "
            "its chosen literature-calibration rules. They are not direct "
            "probabilities that real campaigns behave this way."
        )

        st.subheader("Distribution of λ*")

        valid_lambda = mc["lambda_star"].dropna()
        if len(valid_lambda):
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.hist(valid_lambda, bins=30)
            ax.set_xlabel("λ*")
            ax.set_ylabel("Simulation count")
            ax.set_title("Monte Carlo Distribution of Organizational Crossover λ*")
            st.pyplot(fig, use_container_width=True)
        else:
            st.caption(
                "No λ* values to plot: no run has a crossover inside [0,1]. "
                "With Δ = 0 this is guaranteed, because both groups share the "
                "same persistence and the time horizon cannot change their "
                "ranking. Raise Δ to explore when a crossover appears."
            )

        st.subheader("Probability Youth Profile Has Higher Organizational ROI Across λ")

        probability_df = youth_preferred_probability(
            mc, np.linspace(0.0, 1.0, 101)
        ).rename(
            columns={
                "lambda": "λ",
                "probability": "P(Youth profile has higher organizational ROI)",
            }
        ).set_index("λ")

        st.line_chart(probability_df)

        st.caption(
            "This curve is conditional on the Version 3 model, evidence bands, Δ, "
            "support-probability scenario, β, and horizon. It is not a direct "
            "estimate of real-world campaign behavior."
        )

        st.subheader("ROI-gap uncertainty")

        gap_df = pd.DataFrame(
            {
                "Current-election gap (Youth - General)": (
                    mc["young_current_roi"] -
                    mc["general_current_roi"]
                ),
                "Long-run gap (Youth - General)": (
                    mc["young_democratic_roi"] -
                    mc["general_democratic_roi"]
                ),
                "Organizational gap (Youth - General)": (
                    mc["young_org_roi"] -
                    mc["general_org_roi"]
                ),
            }
        )

        st.dataframe(
            gap_df.describe(percentiles=[0.1, 0.5, 0.9]).T,
            use_container_width=True,
        )

        st.subheader("How the youth persistence premium Δ changes the picture")

        sweep_n = min(int(n_sims), 5000)
        with st.spinner("Sweeping Δ from 0 to 0.5..."):
            sweep = cached_delta_sweep(
                y_support / 100.0, e_support / 100.0,
                float(beta), int(horizon), float(lam),
                sweep_n, int(seed), cost_year,
                (ext.lost_contact_rate, ext.household_multiplier,
                 ext.established_persistence_ceiling),
            )
        appear = first_appearance(sweep, "lambda_crossing_rate")
        if appear is None:
            st.info(
                "**The intertemporal paradox does not appear in this range** "
                "(Δ from 0 to 0.5) under these settings."
            )
        else:
            st.info(
                f"**The intertemporal paradox first appears at "
                f"Δ ≈ {appear:.3f} under these settings** (first grid point, "
                f"step 0.025, at which any run has a λ crossover in [0,1])."
            )
        sweep_plot = sweep.set_index("delta")[
            [
                "combined_reversal_rate",
                "intertemporal_reversal_rate",
                "partisan_reversal_rate",
                "lambda_crossing_rate",
            ]
        ].rename(
            columns={
                "combined_reversal_rate": "Combined reversal (R^C vs R^D)",
                "intertemporal_reversal_rate": "Intertemporal reversal",
                "partisan_reversal_rate": "Partisan reversal",
                "lambda_crossing_rate": "λ-crossover rate (λ* in [0,1])",
            }
        )
        sweep_plot.index.name = "Δ (youth persistence premium)"
        st.line_chart(sweep_plot)
        st.caption(
            f"Each point is a separate Monte Carlo run ({sweep_n:,} draws, "
            f"same seed at every Δ) with all other settings as selected. "
            "Δ is a scenario variable. Rates are conditional on the model, "
            "not real-world probabilities. With Δ = 0 both groups have the "
            "same persistence, so λ* can never fall inside [0,1]. The "
            "intertemporal and λ-crossover lines coincide by construction; "
            "the partisan line does not depend on Δ."
        )

        csv = mc.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Monte Carlo draws (CSV)",
            csv,
            file_name="democratic_roi_monte_carlo.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------
# Sensitivity
# ---------------------------------------------------------

with tabs[4]:
    st.subheader("Sensitivity Analysis")

    persistence_grid = np.linspace(0, 1, 51)
    lambda_grid = np.linspace(0, 1, 51)
    matrix = np.zeros((51, 51))

    for i, persistence in enumerate(persistence_grid):
        y_temp = VoterGroup(
            young.name,
            young.cost,
            young.mobilization_effect,
            young.support_probability,
            float(persistence) * (1 - ext.lost_contact_rate),
        )
        for j, l in enumerate(lambda_grid):
            y_val = organizational_roi(
                y_temp, float(l), beta, horizon
            )
            e_val = organizational_roi(
                established, float(l), beta, horizon
            )
            matrix[i, j] = 1 if y_val > e_val else 0

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(
        matrix,
        origin="lower",
        aspect="auto",
        extent=[0, 1, 0, 1],
    )
    ax.set_xlabel("λ — organizational internalization")
    ax.set_ylabel("Youth-profile persistence ρ")
    ax.set_title(
        "Region Where Youth Profile Has Higher Organizational ROI"
    )
    fig.colorbar(
        im,
        ax=ax,
        ticks=[0, 1],
        label="0 = General benchmark preferred; 1 = Youth preferred",
    )
    st.pyplot(fig, use_container_width=True)

    st.markdown(
        """
This plot is deliberately a **sensitivity surface**. It does not claim
that high values of youth persistence are empirically established.
Its purpose is to show which assumptions drive the model's ranking.
"""
    )

    horizons = list(range(0, 11))
    hdf = pd.DataFrame(
        {
            "Future elections": horizons,
            young.name: [
                democratic_roi(young, beta, h, h_mult) for h in horizons
            ],
            established.name: [
                democratic_roi(established, beta, h, h_mult)
                for h in horizons
            ],
        }
    ).set_index("Future elections")

    st.subheader("Sensitivity to analytical time horizon")
    st.line_chart(hdf)


# ---------------------------------------------------------
# Sources
# ---------------------------------------------------------

with tabs[5]:
    st.subheader("Empirical Source Audit Trail")

    st.markdown(
        """
Research Mode is intentionally conservative. Each empirical input
below is tied to a source, while **β, λ, and candidate support
probabilities remain analytical/scenario parameters**.

The two mobilization profiles are not from a single randomized
young-vs.-old comparison, so the app does not attribute profile
differences causally to age.
"""
    )

    params = load_parameters()
    sources = load_sources()

    for _, p in params.iterrows():
        st.markdown(f"### {p['display_name']}")
        st.markdown(f"**Model use:** {p['model_use']}")
        if p["distribution"] == "scenario":
            st.markdown(
                f"**Scenario variable (not estimated):** user-chosen in "
                f"[{p['low']}, {p['high']}]"
            )
            st.markdown(f"**Limitation:** {p['limitation']}")
        else:
            st.markdown(
                f"**Distribution:** {p['distribution']} | "
                f"range [{p['low']}, {p['high']}]"
            )
        if not pd.isna(p["mean"]):
            st.markdown(f"**Mean/point:** {p['mean']}")
        if not pd.isna(p["sd"]):
            st.markdown(f"**SD/SE used:** {p['sd']}")

        source = sources[sources["source_id"] == p["source_id"]]
        ctx = context_sources_for_parameter(p["parameter_id"])
        if not ctx.empty:
            with st.expander("Context sources (not calibration)"):
                for _, cs in ctx.iterrows():
                    st.markdown(f"**{cs['source_id']}** — {cs['citation']}")
                    st.markdown(f"*Key result:* {cs['key_result']}")
                    st.markdown(f"*Limitation:* {cs['limitation']}")
                    st.markdown(f"*URL:* {cs['url']}")
        if not source.empty:
            s = source.iloc[0]
            with st.expander("Study details"):
                st.markdown(f"**Citation:** {s['citation']}")
                st.markdown(f"**Context:** {s['context']}")
                st.markdown(f"**Key result:** {s['key_result']}")
                st.markdown(f"**Limitation:** {s['limitation']}")
                st.markdown(f"**URL:** {s['url']}")

    st.subheader("Full source table")
    st.dataframe(sources, use_container_width=True, hide_index=True)


# ---------------------------------------------------------
# Methodology
# ---------------------------------------------------------

with tabs[6]:
    st.subheader("Formal Model")

    st.markdown("### Current-election candidate-specific return")
    st.latex(r"R_g^C = \frac{s_g m_g}{c_g}")

    st.markdown(
        r"""
where \(s_g\) is support probability, \(m_g\) is the immediate
mobilization effect, and \(c_g\) is mobilization cost.
"""
    )

    st.markdown("### Geometric downstream-effect assumption")
    st.latex(r"p_{g,t} = m_g \rho_g^t")

    st.markdown(
        r"""
where \(\rho_g\) is the persistence multiplier for voter group \(g\).
"""
    )

    st.markdown("### Long-run democratic-participation return")
    st.latex(
        r"R_g^D = \frac{m_g + \sum_{t=1}^{T}\beta^t p_{g,t}}{c_g}"
    )

    st.markdown("### Organization-specific return")
    st.latex(
        r"R_{g,j}^O = "
        r"\frac{s_{g,0}m_g + "
        r"\lambda_j\sum_{t=1}^{T}\beta^t s_{g,t}p_{g,t}}{c_g}"
    )

    st.markdown("### Internalization parameter")
    st.latex(r"\lambda_j \in [0,1]")

    st.markdown(
        r"""
\(\lambda_j\) represents the share of future electoral value that
organization \(j\) effectively values or expects to internalize.
"""
    )

    st.markdown("### Ranking-reversal definitions (Version 3)")
    st.markdown(
        """
Version 2 reported a single "ranking reversal" (R^C vs R^D). Because R^C
includes the support probability s and R^D does not, that comparison can
flip purely because of partisan selectivity, even when nothing about the
future matters. Version 3 therefore reports three reversals:
"""
    )
    st.latex(
        r"\text{Partisan: }\operatorname{sign}\!\left(\tfrac{s_Y m_Y}{c_Y}"
        r"-\tfrac{s_E m_E}{c_E}\right)\neq"
        r"\operatorname{sign}\!\left(\tfrac{m_Y}{c_Y}-\tfrac{m_E}{c_E}\right)"
    )
    st.latex(
        r"\text{Intertemporal: }\operatorname{sign}\!\left(R^O_Y(0)-R^O_E(0)\right)"
        r"\neq\operatorname{sign}\!\left(R^O_Y(1)-R^O_E(1)\right)"
    )
    st.latex(
        r"\text{Combined: }\operatorname{sign}\!\left(R^C_Y-R^C_E\right)"
        r"\neq\operatorname{sign}\!\left(R^D_Y-R^D_E\right)"
    )
    render_reversal_explanations()
    st.markdown(
        """
The project's **Democratic ROI Paradox** in the intertemporal sense is the
intertemporal reversal: the short-horizon and fully internalizing
organizations disagree, with partisan support held fixed.
"""
    )

    st.subheader("Proposition 1: the reversal window")
    st.markdown(
        r"""
Let $x_g = s_g m_g / c_g$ (current-election ROI), $K_g = \sum_{t=1}^{T}(\beta\rho_g)^t$,
$S_g = 1 + K_g$, and $a = x_Y / x_E$. With future support equal to current
support, organizational ROI is $R^O_g(\lambda) = x_g\,(1 + \lambda K_g)$.
"""
    )
    st.markdown(
        "**Proposition 1.** A short-horizon organization (λ=0) prefers "
        "established voters while a fully internalizing one (λ=1) prefers "
        "young voters if and only if"
    )
    st.latex(r"\frac{S_E}{S_Y} < a < 1.")
    st.markdown(r"With an infinite horizon ($T\to\infty$, $\beta\rho_g<1$) the window is")
    st.latex(r"\frac{1-\beta\rho_Y}{1-\beta\rho_E} < a < 1.")
    st.markdown("The crossover threshold, valid only when it lies in [0,1], is")
    st.latex(r"\lambda^* = \frac{1-a}{a K_Y - K_E}.")
    st.markdown(
        r"""
**Proof sketch.** At λ=0, $R^O_g = x_g$, so established voters are preferred
iff $x_E > x_Y$, i.e. $a < 1$. At λ=1, $R^O_g = x_g S_g$, so young voters are
preferred iff $x_Y S_Y > x_E S_E$, i.e. $a > S_E/S_Y$. Both hold iff
$S_E/S_Y < a < 1$. Because $R^O_g$ is linear in λ, the two lines cross once
in between: $a(1+\lambda K_Y) = 1 + \lambda K_E$ gives
$\lambda^* = (1-a)/(aK_Y - K_E)$. For the infinite horizon,
$S_g = 1/(1-\beta\rho_g)$. ∎

**Corollary.** If $\rho_Y = \rho_E$ then $S_Y = S_E$ and the window is empty,
which is why Version 2's common persistence draw could never produce an
intertemporal reversal. If $a \ge 1$, young voters already win on current
ROI and there is nothing to reverse.
"""
    )

    st.subheader("Optional extensions (off by default)")
    st.markdown(
        r"""
- **Mobility.** Young voters' effective internalization at election $t$ is
  $\lambda(1-\mu)^t$, equivalent to using $\rho_Y(1-\mu)$ in $R^O$. $R^D$ is
  unchanged. Proposition 1 holds with that substitution.
- **Spillover.** $R^D_g = [m_g + h\sum_t \beta^t p_{g,t}]/c_g$ with $h \ge 1$
  for both groups (household contagion mechanism: Nickerson 2008). No value is
  taken from the paper.
- **Ceiling.** $\rho_{E,\text{eff}} = \min(\rho_E, \text{ceiling})$, applied
  after $\rho_Y = \min(\rho_E + \Delta, 0.99)$.

All three are scenario variables, not estimates.
"""
    )

    st.subheader("How Research Mode is calibrated")

    st.markdown(
        r"""
**Youth mobilization effect.** The youth-canvassing profile uses a
7–10 percentage-point range reported in a Pew/CIRCLE synthesis of
randomized youth GOTV field experiments.

**Youth contact cost.** The same report gives $11–$14 per additional
vote for youth door-to-door canvassing. Because the formal model needs
cost per contact/attempt, Research Mode derives a corresponding
per-contact cost in each Monte Carlo draw using the relationship below.
"""
    )

    st.latex(
        r"c_Y = m_Y \times "
        r"\left(\text{cost per additional vote}\right)"
    )

    st.markdown(
        r"""
This is a derived approximation and is labeled as such.

**General canvassing benchmark.** Gerber & Green's New Haven field
experiment supplies a broad registered-voter canvassing benchmark.
The research-mode distribution uses the reported personal-contact
effect estimate and uncertainty, while contact cost uses the study's
reported approximate $1.50 personal-contact cost.

**Persistence.** Coppock & Green conclude from experiments and
regression-discontinuity evidence that voting is habit-forming and
report an average effect of roughly 10 percentage points, with
important contextual heterogeneity. The model therefore uses a
conservative 0.05–0.10 analytical evidence band for the persistence
multiplier in Monte Carlo rather than claiming a precise age-specific
persistence estimate.

**Group-specific persistence (Version 3).** The evidence band is used
for the general benchmark's persistence ρ_E. Young voters' persistence
is ρ_Y = min(ρ_E + Δ, 0.99), where Δ is the **youth persistence
premium**, a scenario variable that defaults to 0. Version 3 therefore
still **does not assume** that young voters have stronger persistence;
it lets you ask how large that advantage would have to be.

Why this matters: when ρ_Y = ρ_E, both groups' future value is the same
multiple of their current value, so neither the time horizon nor λ can
change which group ranks first. Version 2 drew one common persistence
value for both groups, so its λ* histogram was empty by construction.
"""
    )

    st.subheader("Monte Carlo logic")
    st.markdown(
        """
Each simulation draws uncertain inputs from the stored distributions,
recomputes all three ROI measures, tests whether the rankings reverse,
and solves for λ* when an organizational crossover exists inside
[0,1].

The Monte Carlo answers:

> How often does the model produce a ranking reversal under the
> specified evidence bands and analytical assumptions?

It does **not** answer:

> What is the real-world probability that campaigns underinvest in
> young voters?

That stronger claim would require a much richer empirical design.
"""
    )

    st.subheader("Important limitations")
    st.markdown(
        """
- The two literature profiles differ across studies, years, places,
  and organizational settings; they are not an age-only comparison.
- λ is theoretical and currently unobserved.
- β is normative/analytical rather than empirical.
- Candidate support probabilities are scenario inputs.
- Geometric persistence is a simplifying structure.
- Campaigns optimize over more than turnout: persuasion,
  fundraising, volunteer recruitment, geography, coalition-building,
  information, and legal constraints are omitted.
- Historical cost figures are not inflation-adjusted by default. The
  optional CPI-U adjustment stays disabled until every cost input has a
  verified dollar year, and even then it cannot reconcile the different
  cost definitions (per additional vote vs. per contact).
- As calibrated, young voters are the cheaper current investment, so the
  under-investment hypothesis (H1) is not supported by these cost inputs
  alone.
- The youth persistence premium Δ is a scenario variable. Any
  intertemporal reversal in Research Mode depends on it.
"""
    )


# ---------------------------------------------------------
# About
# ---------------------------------------------------------

with tabs[7]:
    st.subheader("About the Project")

    st.markdown("### Created by")
    st.markdown("**Yatin Karri — VCU Political Science**")

    st.markdown(
        """
The Democratic ROI Simulator is a public companion to an independent
research project on the political economy of voter mobilization.

**Democratic Investment Externality** is the project's working term
for a possible intertemporal incentive problem: an organization may
bear the present cost of creating a participant while internalizing
only part of the future electoral value generated by that
participation.

**Democratic ROI Paradox** is the project's working term for a
ranking reversal between current-election electoral return and a
long-run participation benchmark.

These labels are original working concepts for this project and
should not be represented as established political-science terms.

The simulator is designed for **aggregate theoretical and research
analysis**. It is not built to identify, rank, persuade, or target
individual voters. Monte Carlo rates are conditional on the model and its
calibration rules; they are not real-world probabilities.

**Version 3** separates young and established voters' persistence (via the
scenario variable Δ), splits ranking reversals into partisan,
intertemporal and combined channels, adds the analytic reversal window
(Proposition 1), and makes the cost calibration's limits explicit.
See `CITATION.cff` in the repository to cite this software.
"""
    )


# ---------------------------------------------------------
# Shareable scenario link
# ---------------------------------------------------------

_shared = write_scenario_to_url(mode, lam)
st.sidebar.divider()
st.sidebar.subheader("🔗 Copy link to this scenario")
st.sidebar.caption(
    "Your browser's address bar now encodes the main settings (mode, β, T, "
    "λ, supports, Δ, seed). Copy the URL to share or cite this exact "
    "scenario. Other inputs use their defaults when the link is opened."
)
st.sidebar.code("?" + "&".join(f"{k}={v}" for k, v in _shared.items()), language=None)
