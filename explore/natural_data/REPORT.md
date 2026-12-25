# Natural data: does the problem appear without anyone inducing it?

**Yes, in both datasets I ran.** Treatments and outcomes are real, and the true effect is exactly zero because each outcome is measured before the treatment starts.
Adjusting for a z-scored history left as much bias as not adjusting at all in the federal rule data, and half or more of it in the grocery data. Adding the mean and log SD removed 96 to 97% and 60 to 84%.
Limits: both benchmarks are nulls, not trials with a non-zero effect, and RevIN did not behave quite as the paper's Proposition 3(a) says.

Design and change log: `DESIGN.md` (written before any estimate). All numbers: `results.csv`. Code: `src/`. Data: `data/natural/` (not in git).

## Candidates, ranked
"Checked" means I opened the source or downloaded the files. Entries marked "from literature" are from search results or general knowledge and were not opened.

| # | Dataset | Units and series | Who decides, and how | Benchmark | Licence | Access | Main threat |
|---|---|---|---|---|---|---|---|
| 1 | **Labor Surplus Areas** (US Dept of Labor lists + BLS county unemployment + Census poverty). **Used.** | about 3,000 counties a year, 24 months, FY2017 to FY2025; lists back to 2005 as PDF | Federal rule: mean of the 24-month window against a threshold | Exact null (outcome before the list takes effect); threshold design also possible | US public domain; BLS copy taken from DBnomics (ODbL) | Open, checked. BLS's own site refuses anonymous scripts | No overlap in the raw window, so estimates rest on the outcome model or on counties near the threshold; revised data |
| 2 | **Complete Journey** grocery panel. **Used.** | 2,469 households, 52 weeks, 27 campaigns | Retailer picks households; rule undocumented | Exact null (weeks before the campaign) | R package on CRAN says CC0; the original 84.51° terms were not found | Open, checked | Retailer may have used the placebo weeks too |
| 3 | Low Carbon London smart meters | 5,567 homes, half-hourly, 2011 to 2014; 1,122 on a variable tariff in 2013 | Volunteers | Placebo in 2012 | CC BY (London Datastore page) | Open, page checked, 10 GB unpacked | Selection on level may be weak |
| 4 | SNAP work-rule waivers | US counties, monthly unemployment | State request; 24-month mean at least 20% above national | Exact null, or threshold | US public domain | Letters are open; status must be coded by hand | Areas are grouped by states to qualify |
| 5 | Cobb County water messages (Ferraro and co-authors) | over 100,000 homes, monthly water use | Randomised, with a neighbouring county as non-experimental comparison | Randomised trial, non-zero effect | Not stated in the record | **Needs the user.** Harvard Dataverse refused automated requests; unclear whether the comparison county is in the public files | Selection is by county, not by level |
| 6 | Voter mobilisation calls, Iowa and Michigan (Arceneaux, Gerber, Green) | 60,000 households | Whoever answered the phone | Randomised trial | Not checked | Listed as downloadable at Yale ISPS, not opened | History is a few yes/no votes, so mean and SD mean little |
| 7 | EU regional funds, 75% of mean GDP per head | about 250 regions, yearly | Rule on a 3-year mean level | Threshold design | Eurostat reuse policy, not checked | From literature | Few units, noisy benchmark |
| 8 | eICU demo; PhysioNet 2012 challenge | about 2,500 and 12,000 ICU stays, hourly | Clinician, on blood pressure or oxygen level | Placebo only | ODbL; ODC-BY | Open, pages checked | Clinicians act on far more than the series |
| 9 | UK speed cameras and STATS19 collisions | sites, yearly counts | Past guidance used collision-count thresholds | Placebo | Open Government Licence, not checked | No single site list found | Site list must be built by hand |
| 10 | Irish CER smart meter trial | about 5,000 homes, half-hourly | Randomised | Trial | Signed request form | **Needs the user** | No confounding unless induced |
| 11 | MIMIC-IV and full eICU | ICU stays | Clinician | None clean | Credentialed | **Needs the user** | Unmeasured severity |

Nothing found meets the full wish list (long series, assignment by level, *and* a randomised non-zero benchmark) with open access.

## A. Labor Surplus Areas: a federal rule that uses the window mean
Each year the US Department of Labor lists places whose mean unemployment over 24 months passes a threshold; listed places get preference in federal contracts from 1 October.
The model's window is those 24 months. The outcome is unemployment in the January to June *before* the list takes effect. By law the listing depends only on the window, so adjusting for the raw window is enough, and the true effect is zero.
23,314 county-years, 3,449 listed, 45 states (DC included; New England left out), eight fiscal years.

**Main result: effect on unemployment, percentage points (truth 0; 95% intervals clustered by state)**

| Arm | Linear | Boosted trees |
|---|---|---|
| none | 3.33 [2.85, 3.82] | 3.33 [2.85, 3.82] |
| raw | -0.09 [-0.19, 0.00] | 0.03 [-0.07, 0.13] |
| z | 3.48 [3.00, 3.95] | 3.27 [2.83, 3.70] |
| z+stats | -0.13 [-0.22, -0.04] | -0.11 [-0.24, 0.02] |
| revin | -0.29 [-0.41, -0.17] | -0.26 [-0.34, -0.18] |
| emb | 3.28 [2.86, 3.70] | 3.15 [2.75, 3.54] |
| emb+stats | -0.14 [-0.23, -0.05] | -0.08 [-0.21, 0.06] |
| z minus z+stats | 3.61 [3.10, 4.11] | 3.38 [2.93, 3.83] |
| z minus raw | 3.57 [3.05, 4.08] | 3.23 [2.81, 3.66] |
| emb minus emb+stats | 3.42 [2.95, 3.88] | 3.22 [2.81, 3.64] |
| z minus revin | 3.77 [3.23, 4.30] | 3.53 [3.06, 4.00] |

Predicted z bias (beta x Delta, linear): 3.37.

All three pre-stated conditions for support hold with both learners. The normalised window carries no information on level: cross-fitted R² is below 0 for z and between -0.01 and 0.01 for the embedding.

**Counties within 2 points of the threshold** (11,421 county-years)

| Arm | Linear | Boosted trees |
|---|---|---|
| none | 1.77 [1.61, 1.92] | 1.77 [1.61, 1.92] |
| raw | -0.04 [-0.12, 0.03] | -0.02 [-0.12, 0.09] |
| z | 1.75 [1.63, 1.87] | 1.71 [1.60, 1.83] |
| z+stats | -0.06 [-0.14, 0.03] | -0.15 [-0.29, -0.00] |
| revin | -0.14 [-0.21, -0.08] | -0.11 [-0.16, -0.05] |
| emb | 1.73 [1.62, 1.84] | 1.70 [1.59, 1.81] |
| emb+stats | -0.04 [-0.11, 0.04] | -0.10 [-0.23, 0.04] |
| z minus z+stats | 1.81 [1.67, 1.95] | 1.86 [1.67, 2.04] |
| z minus raw | 1.80 [1.67, 1.92] | 1.73 [1.58, 1.88] |
| emb minus emb+stats | 1.77 [1.63, 1.90] | 1.80 [1.63, 1.98] |
| z minus revin | 1.90 [1.80, 2.00] | 1.82 [1.72, 1.92] |

Predicted z bias (beta x Delta, linear): 1.81.

**Secondary outcome: county poverty rate, percentage points (truth 0)**

| Arm | Linear | Boosted trees |
|---|---|---|
| none | 7.15 [5.28, 9.01] | 7.15 [5.28, 9.01] |
| raw | 0.82 [-0.09, 1.73] | 0.24 [-0.85, 1.32] |
| z | 7.30 [5.71, 8.89] | 6.83 [5.37, 8.29] |
| z+stats | 0.55 [-0.47, 1.56] | 0.48 [-1.06, 2.01] |
| revin | -3.28 [-4.97, -1.60] | -3.40 [-5.22, -1.58] |
| emb | 7.35 [5.86, 8.84] | 7.01 [5.60, 8.42] |
| emb+stats | 0.73 [-0.24, 1.71] | 0.64 [-0.78, 2.07] |
| z minus z+stats | 6.75 [4.98, 8.53] | 6.35 [4.68, 8.03] |
| z minus raw | 6.48 [4.77, 8.20] | 6.59 [5.17, 8.01] |
| emb minus emb+stats | 6.62 [4.99, 8.25] | 6.37 [4.64, 8.09] |
| z minus revin | 10.58 [8.98, 12.19] | 10.22 [8.44, 12.01] |

Predicted z bias (beta x Delta, linear): 7.37.

**Secondary outcome: 100 x log median income (truth 0)**

| Arm | Linear | Boosted trees |
|---|---|---|
| none | -23.8 [-29.6, -18.1] | -23.8 [-29.6, -18.1] |
| raw | -3.1 [-7.6, 1.3] | -0.1 [-3.8, 3.6] |
| z | -22.9 [-27.8, -17.9] | -21.3 [-25.9, -16.7] |
| z+stats | -2.2 [-6.8, 2.3] | -0.7 [-5.3, 3.9] |
| emb | -23.8 [-28.4, -19.1] | -22.6 [-27.0, -18.2] |
| emb+stats | -3.0 [-7.4, 1.4] | -1.8 [-6.1, 2.5] |
| z minus z+stats | -20.6 [-27.5, -13.8] | -20.7 [-26.0, -15.4] |
| z minus raw | -19.7 [-26.4, -13.1] | -21.2 [-25.9, -16.6] |
| emb minus emb+stats | -20.8 [-27.4, -14.2] | -20.8 [-26.4, -15.2] |

Predicted z bias (beta x Delta, linear): -26.5.

**Sample as first designed, before two faulty lists were removed** (26,592 county-years): same conclusion.

| Arm | Linear | Boosted trees |
|---|---|---|
| none | 3.32 [2.84, 3.80] | 3.32 [2.84, 3.80] |
| raw | -0.08 [-0.17, 0.01] | 0.07 [-0.02, 0.16] |
| z | 3.45 [2.98, 3.92] | 3.25 [2.82, 3.68] |
| z+stats | -0.12 [-0.20, -0.04] | -0.02 [-0.17, 0.13] |
| revin | -0.29 [-0.41, -0.16] | -0.26 [-0.33, -0.18] |
| emb | 3.26 [2.85, 3.68] | 3.14 [2.74, 3.54] |
| emb+stats | -0.13 [-0.22, -0.05] | 0.02 [-0.13, 0.18] |
| z minus z+stats | 3.57 [3.08, 4.06] | 3.27 [2.84, 3.69] |
| z minus raw | 3.53 [3.03, 4.03] | 3.17 [2.77, 3.58] |
| emb minus emb+stats | 3.40 [2.95, 3.84] | 3.12 [2.73, 3.51] |
| z minus revin | 3.74 [3.21, 4.27] | 3.51 [3.04, 3.97] |

Predicted z bias (beta x Delta, linear): 3.27.

### What does not fit the claim neatly
- **RevIN is not exactly harmless.** On unemployment it is off by -0.26 to -0.29 points, with intervals that exclude 0. That is about 8% of the z-score bias. A likely reason is that Proposition 3 assumes the window SD is independent of level; here the two are clearly linked (correlation 0.57 to 0.76 by year; the SD of listed counties is about twice that of the rest). That the link causes the deviation is my reading, not something I tested.
- **RevIN on poverty has the wrong sign** (about -3.3 points). The formula, with a slope of 2.2, would predict a positive bias. The same assumption is the likely cause.
- z+stats with the linear learner is slightly off zero (-0.13 [-0.22, -0.04]), as is the local boosted version (-0.15 [-0.29, -0.00]). These are small next to 3.5 and 1.7.

## B. Complete Journey: who gets a coupon campaign
2,096 households in three large campaigns, 5,302 rows, 3,135 treated. Window: 12 weeks of spending. Outcome: spending in the 4 weeks before the campaign starts, so the campaign cannot have caused it.

**Mean weekly spending, dollars (truth 0; households not chosen spend about $28 a week)**

| Arm | Linear | Boosted trees |
|---|---|---|
| none | 30.3 [27.2, 33.3] | 30.3 [27.2, 33.3] |
| raw | -2.8 [-6.2, 0.6] | 3.6 [1.5, 5.7] |
| z | 31.2 [28.1, 34.2] | 16.2 [13.0, 19.4] |
| z+stats | -3.5 [-6.8, -0.2] | 4.2 [2.0, 6.3] |
| emb | 19.2 [16.1, 22.3] | 18.8 [15.8, 21.8] |
| emb+stats | -1.0 [-3.8, 1.9] | 4.2 [2.0, 6.4] |
| z minus z+stats | 34.7 [31.5, 37.8] | 12.1 [9.8, 14.3] |
| z minus raw | 34.0 [30.8, 37.2] | 12.6 [10.3, 14.9] |
| emb minus emb+stats | 20.2 [17.6, 22.8] | 14.6 [12.3, 16.9] |

Predicted z bias (beta x Delta, linear): 29.1.

**Mean log(1 + weekly dollars), the primary outcome**

| Arm | Linear | Boosted trees |
|---|---|---|
| none | 1.18 [1.10, 1.26] | 1.18 [1.10, 1.26] |
| raw | 0.21 [0.15, 0.27] | 0.23 [0.17, 0.29] |
| z | 1.21 [1.13, 1.29] | 0.59 [0.51, 0.67] |
| z+stats | 0.19 [0.13, 0.26] | 0.24 [0.17, 0.30] |
| revin | 0.03 [-0.02, 0.08] | 0.19 [0.13, 0.25] |
| emb | 0.69 [0.60, 0.77] | 0.67 [0.59, 0.75] |
| emb+stats | 0.20 [0.14, 0.27] | 0.24 [0.18, 0.31] |
| z minus z+stats | 1.02 [0.95, 1.08] | 0.35 [0.30, 0.40] |
| z minus raw | 1.00 [0.93, 1.07] | 0.36 [0.30, 0.41] |
| emb minus emb+stats | 0.48 [0.43, 0.54] | 0.43 [0.37, 0.48] |
| z minus revin | 1.18 [1.11, 1.25] | 0.40 [0.34, 0.46] |

Predicted z bias (beta x Delta, linear): 1.02.

The pre-stated conditions for B hold with both learners. As feared in the design, the raw arm is **not** at zero on the log outcome (0.21 to 0.23). The retailer probably used something beyond the 12-week window, perhaps the outcome weeks themselves.
So B shows the gap between arms, not a clean return to the truth. Here shape reveals much of the level to boosted trees (R² 0.59), which is why their bias is smaller, in line with the leakage argument.

## Threats
1. **Exact null only.** This shows bias where the effect is zero. It does not show recovery of a real non-zero effect.
2. **No overlap in A.** The rule is a threshold, so the raw and z+stats arms lean on the outcome model and on counties near the cut. The partially linear estimator was chosen for this and differs from the paper's plug-in and AIPW. Few independent comparisons remain: residual treatment variance falls from 0.12 to between 0.01 and 0.06.
3. **It may look obvious.** Unemployment persists, and the rule is about level, so a reader may say nobody would z-score here. The answer is that sequence pipelines and frozen forecasters do it by default: the Chronos-Bolt embedding was as biased as z-scoring.
4. **Revised data.** The lists used the figures of the time; the series are today's revisions. The rule recomputed today gives the same answer for 98 to 100% of county-years kept.
5. **Two published lists do not follow the rule** (FY2023 and Texas in FY2018). Dropped before estimation, for reasons that use only treatment and history; results with them are above.
6. **Matching by county name**; a few cities could not be tied to a county, so a few partly listed counties may count as unlisted.
7. **Prior exposure.** Many listed counties were listed the year before. This does not bias the raw arm: given the window, this year's listing is fixed by the rule, whatever happened before.

## Licences
- **DOL lists, BLS unemployment, Census poverty:** US government works, public domain; BLS asks to be credited. The BLS copy came through DBnomics, whose compiled database is under ODbL: credit it, and share an adapted database under the same licence. The derived county table can be released.
- **Complete Journey:** CRAN lists the package as CC0, which allows any use. The data originate with 84.51°, whose own terms I could not find, so cite both and point to the package rather than re-hosting the data.

## Verdict
**Worth adding, and A should lead.** It removes the sentence "assignment is simulated or induced in every study except NSW", its licence is clean, and the assignment rule is written in law. The linear prediction (3.37) is close to the measured bias (3.48).
It is a strong demonstration rather than a transformative one: a null benchmark with a transparent mechanism. A trial with a non-zero effect would be stronger, and I found none that is open.
If it goes in: state the RevIN deviation, and either relax the independence assumption in Proposition 3 or say it fails here. B fits as a short second example, with its non-zero raw arm shown.

## Rerun
From `explore/natural_data`: `src/get_laus.py`, `src/prep_lsa.py`, `src/prep_cj.py`, `src/embed.py` (repository venv), then `src/analyse.py A|A_local|A_aspublished|B`. Raw list files are from dol.gov/agencies/eta/lsa/archives, poverty files from census.gov (SAIPE), notices from federalregister.gov.
