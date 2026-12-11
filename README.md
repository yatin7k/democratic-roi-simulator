# Democratic ROI Simulator — Version 3

A transparent research prototype for **The Democratic ROI Paradox**: do
organizations that optimize for the current election under-invest in young and
first-time voters, because part of the benefit of mobilizing them
(habit-forming turnout) shows up in future elections they may not capture?
λ ∈ [0,1] is how much of that future benefit an organization internalizes.

This is an **aggregate research tool, not a voter-targeting tool**. Monte Carlo
rates are conditional on the model and its calibration rules. They are not
real-world probabilities.

## What's new in Version 3

Version 2's Research Mode could never produce the paradox it was built to
study. Version 3 fixes that, and makes the reasons visible instead of hiding
them:

- **Group-specific persistence.** Version 2 gave both groups the same
  persistence draw. With equal ρ, the long-run multiplier is identical, so
  neither the horizon nor λ can flip a ranking, and the λ* histogram was empty
  by construction. Version 3 uses ρ_Y = min(ρ_E + Δ, 0.99), where Δ is a
  **youth persistence premium**: a *scenario variable*, not an estimate
  (default 0).
- **Δ sweep.** A chart of reversal and λ-crossover rates for Δ from 0 to 0.5,
  with a headline of the form "the intertemporal paradox first appears at Δ ≈ X".
- **Reversals decomposed** into *partisan* (s·m/c vs m/c), *intertemporal*
  (R^O at λ=0 vs λ=1, the Democratic Investment Externality) and *combined*
  (Version 2's R^C vs R^D). Version 2's single rate could be driven entirely by
  partisan selectivity.
- **Proposition 1 (analytic reversal window).** λ=0 prefers established voters
  and λ=1 prefers young voters iff S_E/S_Y < a < 1. The window, a, λ* and a
  plain-English verdict appear in the Results and λ Threshold tabs.
- **Cost comparability made explicit.** `dollar_year` and `cost_definition`
  columns, official BLS CPI-U annual averages (`data/cpi.csv`), and an optional
  dollar-year adjustment that stays disabled until every cost input has a
  verified dollar year. A Research Mode caution notes that, as calibrated,
  young voters are the *cheaper* current investment, so H1 (under-investment)
  is not supported by these cost inputs alone.
- **New context sources** for Δ: Meredith (2009) and Fujiwara, Meng & Vogl
  (2016), plus the previously unused Gerber, Green & Shachar (2003), Dinas
  et al. (2024) and Plutzer (2002). They are context, not calibration.
- **Shareable scenarios.** Main settings live in the URL; copy it to share.
- **Tests** (`tests/`), a **figure script** (`scripts/make_figures.py`) and
  `CITATION.cff`.
- **Advanced extensions** (off by default, scenario-labeled): mobility
  (per-election lost-contact rate for young voters), spillover (household
  multiplier on the long-run benchmark; mechanism from Nickerson 2008) and a
  ceiling on established voters' persistence.

### Monte Carlo at the defaults (equal supports 0.55, β=0.95, T=4, λ=0.5, n=10,000, seed 42)

| Δ | Youth wins current ROI | Partisan | Intertemporal (= λ-crossover) | Combined |
|---|---|---|---|---|
| 0.0 | 82.6% | 0.0% | 0.0% | 0.0% |
| 0.1 | 82.6% | 0.0% | 10.2% | 10.2% |
| 0.2 | 82.6% | 0.0% | 16.0% | 16.0% |
| 0.3 | 82.6% | 0.0% | 17.4% | 17.4% |

The intertemporal rate is capped at about 17.4%, the share of runs in which
established voters win on current ROI (a < 1). In the rest, young voters already
win, so there is nothing for a longer horizon to reverse.

## Important interpretation rule

Research Mode does **not** estimate a causal age effect. Its youth profile and
general registered-voter benchmark come from different studies, years, places
and cost definitions. They are used to explore the implications of
literature-based parameter ranges, not to prove that young voters have a
particular ROI relative to older voters.

## Run

```bash
python3 -m pip install -r requirements.txt
python3 -m streamlit run app.py
```

## Test

```bash
python3 -m pip install -r requirements-dev.txt
python3 -m pytest
```

## Regenerate the paper figures

```bash
python3 scripts/make_figures.py            # writes PNGs to figures/
python3 scripts/make_figures.py --help     # options (Δ, n, seed, β, T, ...)
```

## Core files

- `app.py`: website
- `model.py`: deterministic formal model, Proposition 1 (`reversal_window`),
  reversal decomposition
- `simulation.py`: Monte Carlo engine, Δ sweep
- `research.py`: source/parameter/CPI loaders and the gated cost adjustment
- `data/parameters.csv`: parameter audit table (incl. dollar year, cost definition)
- `data/sources.csv`: verified source metadata
- `data/cpi.csv`: BLS CPI-U annual averages
- `tests/`: pytest suite
- `scripts/make_figures.py`: figure generation
- `METHODOLOGY.md`: modeling notes, Proposition 1 and proof sketch
- `assumptions.md`: illustrative defaults and scenario variables
- `sources.md`: source notes
- `CITATION.cff`: how to cite this software
- `LICENSE`: MIT License

## Research integrity

The simulator is for aggregate theoretical/research analysis. It does not
identify, rank, persuade or target individual voters.

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Yatin Karri.
To cite the software, see [`CITATION.cff`](CITATION.cff).
