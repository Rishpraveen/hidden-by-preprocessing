# Practice audit protocol
Frozen 2026-12-25 06:21 IST, before any search was run or any project code was opened. Later changes are listed under "Deviations".

**Question.** Among public-code projects that estimate treatment effects, counterfactual outcomes, uplift or policies from time series, how many normalise each window or unit by its own statistics without giving those statistics to the model?

## Sources and queries
S1 arXiv API, sorted by relevance, first 60 per query, submitted 2022-01-01 to 2026-12-25:
 a. all:"counterfactual outcomes" AND all:"over time"
 b. all:"treatment effect" AND all:"time series"
 c. all:"treatment effect" AND all:"longitudinal"  AND (cat:cs.LG OR cat:stat.ML)
 d. all:"time-varying confounding" AND (cat:cs.LG OR cat:stat.ML)
 e. all:"counterfactual" AND all:"time series" AND all:"foundation model"
 f. all:"causal" AND all:"time series" AND all:"pretrained" AND all:"treatment"
 g. all:"uplift" AND (all:"sequence" OR all:"time series")
 h. all:"offline reinforcement learning" AND all:"treatment" AND all:"patient"
S2 GitHub repository search (stars order, first 50 per query, created 2022-01-01 or later, forks excluded):
 "treatment effect time series", "counterfactual outcomes over time", "time-varying treatment effect", "longitudinal treatment effect", "causal transformer counterfactual", "counterfactual time series", "uplift time series", "causal inference time series foundation model"
S3 (ENRICHED, never mixed into prevalence) GitHub code search for instance-normalisation code in causal projects:
 "RevIN treatment propensity", "RevIN counterfactual treatment", "instance_norm treatment_effect", "chronos treatment effect embedding", "revin causal treatment". Purpose: find clear cases, not count them.

## From hits to projects
For S1, the code link is the first github.com/owner/repo in the abstract or comment, else in the arXiv full text, that the text presents as the paper's own code. S1 and S2 are pooled and de-duplicated by repo.

## Inclusion (all required)
1. The repo accompanies a paper, preprint or named empirical study.
2. It estimates treatment effects, counterfactual/potential outcomes, uplift or a treatment policy.
3. The estimator takes a numeric history (two or more time points per unit) as input.
4. Paper or repo dated 2022-01-01 or later.
5. The repo is public and contains the code that prepares model input.
Excluded: causal discovery only, surveys and lists, class exercises, plain re-implementations or forks, forecasting with no intervention, text or image input only.
Order if there are more than 40 eligible: S1 papers by number of queries that hit them, then query order and rank; then S2 by stars. Stop at 40.

## Classification (default configuration; unit = repo)
- **global**: statistics pooled over units/windows (normally the training set), or fixed constants.
- **local-without**: a model input or outcome is centred and/or scaled by the window's or unit's own statistics, and those statistics are not given to the model as input. Flag separately if they are only restored on the output (RevIN style), and if only scale or only the outcome is affected.
- **local-with**: same, but the statistics are given to the model.
- **none**: no input scaling found after reading the data path.
- **unclear**: data path missing or not decidable from the code.
Local normalisation that exists only as a non-default option is recorded in a separate column. LayerNorm on hidden states is not counted. A mixed repo takes the class of its main experiment, with the rest in notes.
**Treatment depends on level**: yes (simulator or stated policy does this) / plausible (observational) / no (randomised or independent) / unclear.
Evidence for each: repo, commit, file, line, quoted code. No code seen means unclear.

## Reported
Counts with denominators for S1+S2 only, Wilson 95% intervals, split by default/option and by use of pretrained forecasters. S3 cases are reported apart.

## Deviations
(none at freezing)
- 06:26 D1. S2: the gh command line treated each query as an exact phrase (11 hits). Re-run as keyword queries through the search API, same words.
- 06:26 D2. S3: results were word lists and paper lists, so queries were repeated with language:python and shorter wording. S3 is outside the prevalence count.
- 06:26 D3. Extension S4, added after seeing titles only and before opening any project code: S1+S2 will give fewer than 25 eligible projects. S4 = all works dated 2022 or later that cite Causal Transformer (arXiv 2204.07258), CRN (2002.04083) or TE-CDE (2206.08311), from Semantic Scholar. Same link, inclusion and classification rules. Counts are given for S1+S2 and for S1+S2+S4.
- D4. The cap of 40 was not applied: every repo judged eligible and readable was classified, giving 56 (those left out are listed in REPORT.md). This was decided when some classifications were already known, so S1+S2 is always reported separately as the primary count.
- D5. Code hosted only on anonymous.4open.science was skipped, because it has no commit hash.
- D6. The GSTUNet clone came back empty. Its files were read by raw URL at the recorded commit.
- D7. "Treatment depends on level" gained the value "no (within-series design)" for models that learn an effect from variation inside one series.
- D8. Two toolkits (clairvoyance, temporai) count as "named empirical study" because each has a paper. Their class describes the documented pipeline.
