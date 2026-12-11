# Version 3 Default Assumptions (Illustrative Mode)

These are **illustrative values only**. They are unchanged since Version 1.

They are chosen to demonstrate that a ranking reversal can occur mathematically.
They are not estimates of real voter behavior.

## Young / First-Time Voters

- Cost per contact: $5.00
- Immediate turnout effect: 3 percentage points
- Candidate support probability: 55%
- Persistence parameter rho: 0.60

## Established Voters

- Cost per contact: $5.00
- Immediate turnout effect: 5 percentage points
- Candidate support probability: 55%
- Persistence parameter rho: 0.15

## Global

- beta: 0.95
- horizon: 4 future elections
- lambda: user-selected (default 0.50)

With these values a = 0.6 lies inside the Proposition 1 reversal window
(0.534, 1), and lambda* is about 0.734.

## Research Mode scenario variables (Version 3)

- Youth persistence premium Delta: default 0 (rho_Y = rho_E). This is a
  scenario variable, not an estimate.
- Support probabilities: default 55% for both profiles.
- Cost dollar-year adjustment: off (disabled until every cost input has a
  verified dollar year).

## Why keep this file?

Every version of the project should distinguish:
1. model structure,
2. illustrative assumptions,
3. literature-calibrated empirical inputs,
4. scenario variables (beta, lambda, support, Delta).

That prevents a demonstration value from accidentally being presented as an
empirical finding.
