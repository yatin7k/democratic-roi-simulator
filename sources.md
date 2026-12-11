# Source Notes

The machine-readable source audit is in `data/sources.csv`.

## Youth mobilization

Young Voter Strategies / CIRCLE (2006), *Youth Voter Mobilization Tactics*.
The report synthesizes randomized youth GOTV field experiments and reports
roughly 7–10 percentage-point effects for door-to-door canvassing and roughly
$11–$14 per additional vote.

## General canvassing benchmark

Gerber & Green (2000), APSR.
Randomized New Haven GOTV experiment. The paper reports strong effects of
personal canvassing; the covariate-adjusted two-stage estimate is about 9.8
percentage points with SE about 2.2 points.

## Habit formation

Gerber, Green & Shachar (2003) show downstream effects of randomized
mobilization.

Coppock & Green (2016) synthesize/extend experimental and regression-
discontinuity evidence and conclude that voting is habit-forming, with public
summaries describing an average effect on future voting around 10 percentage
points and substantial heterogeneity.

Dinas et al. (2024) emphasize that early voting experiences have
context-dependent downstream effects.

Plutzer (2002) provides a developmental theory of turnout in young adulthood.

Meredith (2009, QJPS) uses voting-age eligibility discontinuities and finds
that past presidential-election eligibility raises later participation, with
effects lasting several cycles (per the publisher abstract).

Fujiwara, Meng & Vogl (2016, AEJ: Applied) use election-day rainfall as a
turnout shock in U.S. county data and find evidence of habit formation in
voting (per the publisher abstract).

These five habit-formation sources are linked to the youth persistence premium
Δ as **context only**. None of them provides a youth-minus-established
persistence differential in this model's units, so Δ remains a scenario
variable. Numeric estimates from Meredith (2009) and Fujiwara, Meng & Vogl
(2016) are marked "TODO: verify" in `data/sources.csv` until checked against
the papers themselves.

## Prices

U.S. Bureau of Labor Statistics CPI-U annual averages (series CUUR0000SA0) are
stored in `data/cpi.csv` for the optional dollar-year adjustment.

## Rule for future updates

Never add an empirical parameter unless:
1. the source has been personally verified,
2. the quantity and units match the model,
3. the study context is documented,
4. uncertainty is represented honestly,
5. limitations are stated.
