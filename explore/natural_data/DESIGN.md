# Design, fixed before any estimate
Written: 2026-12-25T06:27:16+05:30. At this point the raw files had been downloaded and file layouts, list sizes and campaign sizes looked at. No outcome had been tabulated, plotted or related to treatment.
Later changes go only in the log at the end, with a time and a reason. Every dataset on which an estimate is computed is reported: there are two, A and B.

## Common idea: exact-null placebo
The outcome is measured **before** the treatment starts, so the true effect is exactly zero for every unit and every weighting of units. Any non-zero estimate is bias or noise.
Outcome and treatment are real. Nothing is simulated, subsampled or induced.

## A. Labor Surplus Areas (primary)
**Rule.** Each year the US Department of Labor lists places whose average unemployment over two past calendar years is at least 120% of the national average (floor 6%, ceiling 10%). Listed places get preference in federal contracts from 1 October.
So the law assigns treatment by the *mean of a 24-month window*, which is exactly what window normalisation deletes.
**Why ignorability holds.** Within a fiscal year the listing is a function of the window. Given the window, it cannot depend on anything else, apart from data revisions and rounding.
- Units: county x fiscal year, FY2017 to FY2025 (all years with a spreadsheet list and complete public monthly data).
- Window X: 24 monthly unemployment rates, not seasonally adjusted, January of year F-3 to December of F-2. Source: BLS LAUS through DBnomics.
- Treatment A: the whole county is on the published list. Excluded: county-years where only a city, town or "balance of county" is listed; the six New England states (listing is by town); Puerto Rico; incomplete windows.
- **Primary outcome Y1**: mean unemployment rate January to June of F-1. After the window, before the list takes effect in October of F-1.
- Secondary outcome Y2: county poverty rate in year F-2 (Census SAIPE), before the list exists. Secondary outcome Y3: 100 x log median household income in F-2.
- Estimand: overlap-weighted effect from a partially linear model, truth 0. Chosen because a threshold rule gives no overlap in the raw window, which rules out inverse weighting; residual-on-residual regression puts its weight where overlap exists.

## B. Complete Journey grocery campaigns (secondary)
2,469 US households, all purchases in 2017, and the list of who received each coupon campaign. The retailer's selection rule is not documented; dependence on past spending is plausible but unverified.
- Units: household x campaign, for the three large Type A campaigns with enough history: 8 (8 May), 13 (8 August), 18 (30 October).
- Window X: 12 weekly totals, log(1 + dollars), ending 28 days before the campaign start. At least 4 weeks with purchases.
- **Outcome**: mean of log(1 + weekly dollars) in the 4 weeks just before the start. Secondary: mean weekly dollars.
- Treatment: household received the campaign.
- Known weakness, stated in advance: the retailer may have used the outcome weeks themselves to choose households. Then even the raw arm is above zero. B is therefore a comparison of arms, not a clean null like A.

## Arms (same units, folds and learners in every arm)
| Arm | Features |
|---|---|
| none | period only |
| raw | the window, globally scaled |
| z | (X - m) / s |
| z+stats | z, m, log s |
| revin | outcome model on (Y - m) / s from z, mapped back; treatment model from z. Only where Y has the units of X (A: Y1; Y2 as an off-target use; B: log outcome) |
| emb | frozen Chronos-Bolt tiny embedding, 16 principal components fitted on training folds |
| emb+stats | the same with m, log s |

## Estimation
- theta = sum (A - e)(Y - g) / sum (A - e)^2, with g = E[Y|X], e = E[A|X], fitted separately within each period (fiscal year or campaign), then pooled.
- 5-fold cross-fitting. Folds keep states (A) or households (B) together. Average over 5 fold splits.
- Learners: linear (ridge, penalty by internal validation, standardised inputs) and boosted trees (150 rounds, rate 0.05, 8 leaves, 20 per leaf). Same settings for g and e. No tuning.
- Standard errors clustered by state (A) or household (B), t intervals. Contrasts between arms use the paired influence functions.
- Local version of A: only counties whose two-year mean is within 2 points of that year's threshold.
- Diagnostics without outcomes: cross-fitted R^2 of m from z and from the embedding; share of listings that match the rule recomputed from today's revised data.
- Theory check (A, linear): predicted bias = beta x Delta, with Delta the partial effect of A on m given z, and beta the slope of Y on m given z and s among unlisted counties.

## What I expect, and what would count against the claim
Expected: z and emb clearly positive for Y1; z+stats and raw near 0; revin near 0 for Y1, because next-period unemployment moves about one-for-one with level.
**Support** (A, Y1, full sample) needs all of these in BOTH learners:
1. the z interval excludes 0;
2. |z+stats| and |raw| are each at most one third of |z|;
3. the interval for z minus z+stats excludes 0.

**Against the claim**: z is near 0 (shape already reveals level, so the problem does not matter here), or z+stats does not repair it.
**Uninformative**: raw is itself far from 0, because then the benchmark fails.
RevIN biased on Y1 would contradict the paper's Proposition 3(a) in practice.
For B, support means: z is further from 0 than raw and z+stats, both contrasts exclude 0, and z+stats removes at least half of the z error.

## Change log
1. 2026-12-25T06:34:01+05:30, before any estimate from A or B was seen. Comparing lists with the rule (treatment and window only) shows agreement of 98 to 100% in seven of nine years. Two published lists do not follow the rule:
   the FY2023 file lists 97 of about 291 qualifying whole counties, with no visible pattern, and the FY2018 file includes Texas counties with rates as low as 3.4% against a threshold of 6.15%.
   The ignorability argument needs the rule to be followed, so the main sample drops FY2023 and Texas in FY2018. The sample as first written (all rows) is also run and reported ("A_aspublished").
2. 2026-12-25T06:34:01+05:30, before estimates. Row handling: county-years are dropped as "partly listed" using the list of the same year only. One county-year with a missing outcome is dropped. Fiscal-year thresholds are those printed in the Federal Register.
3. 2026-12-25T06:36:35+05:30. Code fix only: a read-only array error stopped design A before any fit. No estimate had been produced.
4. 2026-12-25T07:19:23+05:30, after the runs, record only. The job chain of entry 3 had already moved on to "A_aspublished", which does not touch the faulty line, so that variant ran twice with fixed seeds (same settings, same output file). For about 30 minutes three single-thread processes ran instead of two. No setting was changed after any estimate was seen.
