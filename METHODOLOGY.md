# Methodology — Version 3

## Objective functions

Current-election candidate-specific ROI:

R_C(g) = s_g * m_g / c_g

Long-run democratic participation ROI:

R_D(g) = [m_g + sum_t(beta^t * p_g,t)] / c_g

Downstream assumption:

p_g,t = m_g * rho_g^t

Organization-specific ROI:

R_O(g,j) =
[s_g,0*m_g + lambda_j*sum_t(beta^t*s_g,t*p_g,t)] / c_g

(Future support s_g,t defaults to current support s_g,0.)

## Group-specific persistence and the youth persistence premium (Version 3)

Version 2 drew a single persistence value and gave it to both groups. With
equal persistence, both groups' future value is the same multiple of their
current value, so neither the time horizon nor lambda can change which group
ranks first, and lambda* can never fall inside [0,1]. The Version 2 lambda*
histogram was therefore empty by construction.

Version 3 separates the two:

- rho_E is drawn from the `habit_multiplier` evidence band (0.05–0.10).
- rho_Y = min(rho_E + Delta, 0.99).

Delta, the **youth persistence premium**, is a **scenario variable, not an
empirical estimate**. It defaults to 0. Meredith (2009), Fujiwara, Meng & Vogl
(2016), Gerber, Green & Shachar (2003), Dinas et al. (2024) and Plutzer (2002)
are linked to Delta as context for why a youth persistence advantage is worth
studying. None of them supplies a youth-minus-established persistence gap in
this model's units, and none is used to calibrate Delta.

The Monte Carlo tab sweeps Delta from 0 to 0.5 (21 steps, same seed at every
step) and reports the first Delta at which any run shows an intertemporal
reversal.

## Three kinds of ranking reversal (Version 3)

Version 2 reported one "ranking reversal": R_C versus R_D. R_C includes the
support probability s and R_D does not, so that comparison can flip purely
because of partisan selectivity even when the future plays no role. Version 3
separates three comparisons (each a Young-minus-Established gap that changes
sign):

1. **Partisan reversal**: ranking by s*m/c versus ranking by m/c, both
   current-election only. It comes entirely from the support probabilities and
   says nothing about the future.
2. **Intertemporal reversal (the Democratic Investment Externality)**: ranking
   by R_O at lambda = 0 versus R_O at lambda = 1, with s held fixed. A
   short-horizon organization and a fully internalizing one disagree. This is
   the mechanism the project studies, and it requires the groups to differ in
   persistence.
3. **Combined reversal**: the Version 2 comparison of R_C against R_D. It is
   kept for continuity and mixes the two channels above.

Because R_O is linear in lambda, lambda* lies inside [0,1] exactly when the
lambda = 0 and lambda = 1 rankings differ. The lambda-crossover rate therefore
equals the intertemporal reversal rate.

## Monte Carlo

Research Mode samples uncertain literature-calibrated inputs and recomputes:
- current-election rankings
- long-run participation rankings
- organization-specific rankings
- partisan, intertemporal and combined reversals
- lambda crossover thresholds

The resulting frequencies are conditional on the model and the chosen
calibration. They are not real-world probabilities.

## Calibration caution

The youth profile and general registered-voter benchmark are not taken from a
single age-randomized comparison. Version 3 treats them as study profiles, not
causal age effects.

Persistence is especially uncertain. The simulator uses a conservative
evidence band for the established-voter persistence multiplier and does not
claim that youth persistence exceeds it. Any youth advantage enters only
through the scenario variable Delta.
