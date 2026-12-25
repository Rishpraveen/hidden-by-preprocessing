---
title: "Hidden by Preprocessing: Instance Normalisation Can Turn Observed Confounders into Hidden Ones"
reviewer: automated reviewer (Claude), no second reader
role: adversarial
date: 2026-12-25
manuscript: paper/main.tex (216 lines), tables, results/*.csv as of 06:12
reporting_standard: NeurIPS/ICML reviewer criteria; TMLR criteria for the journal option
---

Evidence labels: **[text]** read in the paper, **[csv]** read in results, **[check]** a small run I made for this review (settings in the Appendix; not peer-checked), **[unverified]** not confirmed.
`results/sequence.csv` was still being written and is not judged.

# 1. Summary
The paper shows that window z-scoring and RevIN remove window mean and scale, so an effect estimator that sees only the normalised window is biased when level drives both treatment and outcome.
It gives a closed-form bias, a leakage bound, a two-statistic repair, and tests on simulators, semi-synthetic shop sales, a subsampled marketing trial and NSW.
The z-score result is correct and holds up. The RevIN formula, the tumour claim about RevIN and the leakage bound do not hold up as written.

## Scores (10-point scale; 6 = weak accept)
| Venue | Score | Confidence (of 5) | Decision |
|---|---|---|---|
| (a) Causal ML or time-series workshop | **6** | 4 | Weak accept, once M2 and M3 are fixed |
| (b) Main conference (NeurIPS, ICML, ICLR) | **3** | 4 | Reject |

# 2. Strengths
1. The z-score formula matches trained networks closely, with two backbones and both estimators [csv].
2. X5 has real histories, real treatments, real outcomes and a trial benchmark. The AIPW bias is stable: 1.29 +- 0.20 points (GRU) and 2.64 +- 0.18 (Chronos) [csv]. I got 1.39 and 2.53 with a different learner (boosted trees) [check].
3. Frozen embeddings really are invariant: I measured a maximum change of 1.6e-6 after `7x + 100` [check].
4. Honest limitations, inconclusive NSW result kept, tables generated from CSV files.

# 3. Major issues, ranked by effect on the decision

**M1. The core looks obvious, and nobody is shown to make the mistake.**
Dropping a confounder biases an estimate; Proposition 1 is, as the paper says, known. The paper names no published causal study that window-normalises its confounder. The causal model it modifies does not: the Causal Transformer code scales with *training-set* mean and standard deviation (`src/data/cancer_sim/dataset.py`, `process_data`, called with `train_scaling_params`). The authors add the flaw and then remove it. In every main experiment the treatment policy is also written as a function of the exact statistic that is deleted. This alone is enough for a main-conference reject.

**M2. The tumour claim about RevIN is not supported (lines 143, Table 2).**
The text says that with strong confounding RevIN has the highest error. I kept the same gamma = 8 histories but *randomised the final treatment*, so there is no confounding at that decision [check, GRU, 5 seeds; the confounded column reproduces the paper]:

| Input | RMSE, confounded | RMSE, randomised | ATE bias, confounded | ATE bias, randomised |
|---|---|---|---|---|
| Global | 0.151 +- 0.019 | 0.143 +- 0.016 | 0.001 | 0.003 |
| z-score | 0.351 +- 0.071 | 0.238 +- 0.018 | **0.307 +- 0.202** | 0.012 +- 0.032 |
| RevIN | 0.407 +- 0.170 | **0.562 +- 0.344** | -0.068 +- 0.064 | -0.101 +- 0.072 |
| z + statistics | 0.173 +- 0.017 | 0.153 +- 0.020 | 0.019 | 0.010 |

- RevIN's error does not fall when confounding is removed, so confounding is not shown to be its cause. The z-score result does survive, but in the ATE bias column, which the paper does not report.
- Always predicting *zero effect* scores 0.265 +- 0.022 [check]. That beats z-scoring and RevIN in all four networks, and the paper does not say so.
- Only 16 to 27 of 4,000 training patients get both treatments [check]. Poor overlap is a competing explanation.
- "Balancing does not prevent this" has no run with balancing turned off.

**M3. The RevIN amplification result depends on an unusual loss (Proposition 3b).**
The proof fits (Y-m)/s by least squares. Common practice de-normalises inside the model and computes the loss afterwards: PatchTST calls `denorm` at the end of `forward`, and its training loop applies MSE to that output. That weights each window by s squared, and the factor becomes E[s]^2/E[s^2] <= 1. The bias is then *reduced*, not amplified.
At gamma = 1: paper formula 5.34; normalised loss 5.33; de-normalised loss **3.24**, matching the new factor [check, no networks]. AIPW gives 4.15 under both losses.
Fix: state it for a general loss weight w(s) on the normalised residual, with factor E[s]E[w/s]/E[w], and lead with the AIPW result, which does not depend on the loss.
Status: at 06:30, while this review was being written, someone else added a `revin-denorm` arm and the same E[s]^2/E[s^2] factor to `normcausal/`. The paper text and tables did not yet reflect it. That arm should also be run on tumour data, since the loss may explain part of RevIN's error there (not tested here).

**M4. The leakage bound is loose, never evaluated, and unnecessary.**
The paper calls it a contribution but prints no value. At gamma = 1, in SD of level [check]:

| Data | R2 | Bound | Direct estimate of Delta | Unadjusted gap |
|---|---|---|---|---|
| Simulator | 0.00 | 2.05 | 0.85 | 0.80 |
| Shop sales | 0.63 | 1.31 | 0.34 | 0.84 |
| X5 | 0.92 | 0.64 | 0.10 | 0.82 |

For shop sales the bound exceeds the unadjusted gap, so it tells the user nothing. Level is *observed*, so Delta can be estimated directly without outcomes, by using level as the outcome in AIPW. That is a better diagnostic than the bound.

**M5. The headline X5 numbers mix lost information with estimator choices.**
- The abstract quotes plug-in values (40%, 95%). With AIPW they are 39% and **79%** [csv].
- Compression matters: plug-in bias 3.11 +- 0.38 with 16 components, 3.25 +- 0.19 with 64, 1.98 +- 0.95 with all 512 features [check, n = 40,000, 4 seeds]. The interval is wide, but the abstract number may be partly made by the compression step.
- The paper's own small head, given the z-scored window directly, leaves about 9 to 10 points at 20 epochs and 6 to 7 at 80 [check]. Plug-in bias here reflects fitting as well as hidden information.
- GRU and Chronos rows differ in sample size (40,000 and 80,000), seeds (5 and 10) and learner, so "frozen is worse than trained" is not a clean comparison.
- The model is `chronos-bolt-tiny`, the smallest checkpoint, and the paper never says so. One model cannot support a claim about pretrained forecasters.

**M6. The repairs are presented as stronger than the data.**
- Abstract: returning two statistics "does" remove the bias. In the RevIN simulator at gamma = 1.5, repair (a) plug-in leaves 0.61 +- 0.29 (GRU) and 0.36 +- 0.26 (Transformer) on an effect of 5.7 [csv].
- Global scaling is recommended in the conclusion, but in the simulator it has bias 0.10 to 0.12 with the GRU at every gamma, *including gamma = 0* [csv; visible in Figure 1, not discussed]. On X5 it is -0.55 +- 0.47.

# 4. Is it obvious? What is left, and what should lead
**What an expert will dismiss:** Proposition 1, Proposition 2 (omitted-variable bias), the corollary, and "add the variable back".

**What remains after that:**
1. With a frozen, scale-invariant encoder, *no* downstream estimator, sample size or doubly robust method can recover the lost level. The user cannot see this from the embedding. This is an impossibility statement about a widely used type of model.
2. Real shapes leak level, so real bias is far below the worst case: about 40% of the unadjusted bias in shop sales, 8% (GRU) to 18% (Chronos) on X5. This is measurable before outcomes are used.
3. RevIN can be safe when z-scoring is not, depending on how the outcome moves with level.

**Strongest claim:** item 1 with the X5 AIPW result. **The paper does not lead with it.** It opens with the generic bias statement and a formula, which invites the "obvious" objection. Lead with frozen encoders and trial data, move the formula to support, and use the direct Delta diagnostic as the method.

# 5. Number check: text against tables and CSV
The generated tables agree with the CSV files. Values I recomputed and found correct: 34,271 windows, 2,897 products, correlation -0.06, trial effect 3.3 (0.22), 1.4 and 3.2 points, 40% and 95% (plug-in), about 40% and 18% of unadjusted bias, effect of about 5.7, 652 records, AUC and p-values, NSW statements, Turner percentages.

| # | main.tex line | Text | Evidence | Type |
|---|---|---|---|---|
| 1 | 133 | Repair (b) is only partial at gamma = 1.5 | Transformer is already off at 0.5 and 1: 0.075 +- 0.058, 0.075 +- 0.064 (z-score); 0.41 +- 0.25, 0.42 +- 0.28 (RevIN). `table_controlled.csv` | Wrong |
| 2 | 128-129 | Effects use two-fold cross-fitting except tumour; cells are seed means with t-intervals | NSW uses five folds and bootstrap intervals (`nsw.py`, `crossfit`, `boot`) | Wrong |
| 3 | 144, refs.bib 100 | "Turner et al." | arXiv lists Zmyslowski first, Turner second | Wrong |
| 4 | 22-23 | The two statistics remove the bias | See M6 | Overstated |
| 5 | 24, 154 | RevIN "nearly harmless" | -0.036 +- 0.025 and -0.032 +- 0.021 on an effect of 0.2: 16 to 18%, intervals exclude zero. `table_retail.csv` | Overstated |
| 6 | 143 | RevIN worst "with strong confounding" | Arithmetic correct, cause not shown (M2) | Unsupported |
| 7 | 170 | R2 is 0.00 in the simulator | -0.006, which rounds to -0.01. `table_leakage.csv` | Rounding |
| 8 | 170-171 | R2 of 0.56 "given the normalised window", tumour | The predictor also used past doses; the CSV label says so | Omission |
| 9 | 171-172 | X5: R2 0.91 beside 18% | 0.91 is for the window; 18% is for Chronos. The matching GRU value is 8% | Mismatched pair |
| 10 | 173-174 | Embedding 0.86, compressed 0.83, window 0.91 | First is ridge, the other two boosted trees; not like for like | Unfair comparison |
| 11 | 206 | 768 embedding features | True for shop sales; X5 has 512 | Incomplete |
| 12 | 25 | Trial with 200,039 customers | Estimates use 40,000 or 80,000 of about 102,000 kept after rejection | Clarify |
| 13 | 207-208 | "We consider one decision per unit" | Proposition 5 treats K decisions | Contradiction |

The z-score/RevIN formula lies outside the 95% interval in 3 of 24 cells (all narrowly) [csv]. That is acceptable, but "matches" should come with this count.

# 6. Fairness of comparisons
| Item | Finding |
|---|---|
| Tuning | None for trained networks; same budget in each arm, which is fair but favours whichever input is easier to fit (global scaling is hurt in the simulator). |
| 16 components | Chosen on shop sales with seed 77, then reused on X5 without its own check. Report 16, 64 and all. |
| Clipping | AIPW clips at 0.02 and NSW weights at 0.01. **Neither is in the paper.** |
| Seeds, intervals | Five seeds, t-intervals. X5 seeds redraw 80,000 from about 102,000 units, so they overlap heavily and understate population uncertainty. The limitation is stated; the abstract should not imply more. |
| Gamma | Shop sales stops at 1.0 because of overlap at 1.5 (code comment only). Report this, and the gamma = 0.5 results, which also support the claim. |
| Effect of 0.2 | Set by the authors, so "twice the true effect" is arbitrary: with 0.4 it would be "equal to the effect". Report share of unadjusted bias or outcome SD. |
| RevIN | Loss choice (M3); no RevIN + statistics arm for tumour; its propensity repair on shop sales works (-0.001, -0.011) but is not in the table. |
| Global scaling | Missing for Chronos ("--"). Add a simple baseline: raw window or statistics with boosted trees. |

# 7. Minor issues
1. P-validity is defined by Christgau and Hansen (2024); Schulte et al. cite them for it. Credit the origin.
2. Proposition 5 normalises each block separately. A model that normalises the whole history once is not covered.
3. "Design was fixed before estimates were seen" (NSW) has no dated record; design and results are in one commit. Soften or drop.
4. CT uses the authors' settings for coefficient 4 at gamma = 8, with 40 epochs; say so.
5. The policy uses volume 15 days back, which is just outside the model's window, so ignorability given the window is slightly violated in the tumour study.
6. The 1e-5 invariance claim is true but no script or test in the repository produces it.

# 8. Editorial
Name the checkpoint. Put the randomised-decision control in the tumour table. Use one main estimator (AIPW) in the abstract. Fix the author order.

# 9. Methodological assessment
| Criterion | Rating | Reason |
|---|---|---|
| Soundness | 2/4 | z-score sound; RevIN formula conditional on the loss; tumour attribution fails |
| Presentation | 3/4 | Clear and short; leads with the weakest point |
| Contribution | 2/4 | Useful warning; novelty and prevalence not shown |
| Reproducibility | 3/4 | Code and seeds good; clipping, checkpoint and epochs missing from the text; X5 has no licence on file |

# 10. Falsification test (criteria in PLAN.md)
- "E1 bias does not follow the formula": **passed** for z-scoring; **passed only under one loss** for RevIN.
- "E2 shows no practical harm": **split**. z-scoring harms the ATE; for RevIN the harm is not due to confounding.
- "A closer prior paper": none found in their search, which I did not repeat in full. One semantic search of mine found none either.

# 11. Discipline check: reproducibility
I reran the GRU tumour table at gamma = 8 and matched all four cells. My small X5 rerun with the paper's head gave 2.5 to 2.9 points on three seeds, against 3.15 +- 0.26 in the paper; subsample ordering differed.

# 12. Cited evidence audit
| Citation | Claim in paper | Source says | Verdict |
|---|---|---|---|
| Turner et al. 2026 | 2.7 to 8.3% random plans, 4.9 to 3.6% usual plans | Table 3: 2.748, 8.319, 4.854, 3.608 | Numbers correct, author order wrong |
| Schulte et al. 2025 | P-valid; assumed for pretrained features | "assumed to be at least P-valid"; definition cited to Christgau | Correct, credit incomplete |
| Phan et al. 2026 | Normalisation strips routing cues; raw routing repairs it | Yes. Also: window mean stays decodable in Moirai (R2 0.996) | Correct; **the second fact limits any claim about all pretrained models** |
| Connolly et al. 2023 | X5 used as trial data | "marketing trial"; RetailHero, about 200,000 people | Correct |
| Hong et al. 2026 | Forecast accuracy says little about price effect | "does not indicate the accuracy of the predicted effect" | Correct |

# 13. Upgrades, ranked by chance of changing the decision against effort
The chances are my judgement, not measurements.

| Rank | Upgrade | Chance | Effort | What it must show |
|---|---|---|---|---|
| 1 | **(ii) Audit of public code and papers** | High | Low to medium | Fixed sampling frame and written rules; share of repositories or papers that use normalised windows or embeddings *for effect estimation* without the statistics; two coders or a blind recheck. **Risk:** the rate may be near zero, since standard causal models scale globally. Then reframe as a warning for the move to pretrained models. |
| 2 | **(i) Sweep over pretrained models** | High | Medium | At least 8 models and several sizes, *including ones expected to keep level* (Moirai, original Chronos); invariance, level R2, direct Delta and X5 AIPW bias for each; Delta must predict bias across models. A clear split is more convincing than "all fail". |
| 3 | **(vi) Diagnostic tool, built on direct Delta** | Medium-high with rank 2 | Low | Outcome-free number that predicts bias on held-out models and datasets, with false-alarm and miss rates. Weak alone. |
| 4 | **(iv) Naturally confounded real data** | Highest if it works | High, uncertain | Real assignment that depends on level, plus a credible benchmark (trial arm or known threshold rule), overlap shown, design fixed in advance. Without a benchmark it is only a difference between estimates. |
| 5 | **(iii) Group-invariance theorem** | Medium | Medium | More than notation: impossibility for any estimator on orbits, exact condition for harmless normalisation, a sharp bound, and one new prediction tested (for example detrending or differencing). |
| 6 | **(v) Sequential plans** | Low | Medium (running) | Growth with K in simulation *and* in one realistic setting. It does not answer "obvious" or "who does this". Appendix. |

**Better ideas to add**
- **A. Re-analyse one published result** that uses normalised windows or frozen embeddings, and show that returning two statistics changes its conclusion. One such case is worth more than any new simulation. Take candidates from the audit; contact the authors first.
- **B. Consequences for decisions:** show on X5 that targeting by the biased model loses purchases against the repaired one, using the trial to score both.
- **C. Randomised-decision control in every study** (as in M2). Cheap, and it separates confounding from poor fit.

**Recommended package:** fix M2 to M5, then 1 + 2 + 3, with A if the audit finds a case. If that lands, I would expect a score of 5 to 6 at a main conference, not a sure accept.

# 14. Questions for the authors
1. Which published causal analyses use window-normalised inputs without the statistics?
2. Does Proposition 3(b) hold for the loss that RevIN models normally use?
3. Why does RevIN's tumour error stay high when the final treatment is randomised?
4. What are the X5 results with uncompressed embeddings and larger checkpoints?
5. Why bound Delta when it can be estimated?

# 15. Venues (official pages opened 2026-12-25 unless stated)
| Venue | Date | Fit |
|---|---|---|
| [ICLR 2027 workshops](https://iclr.cc/Conferences/2027/CallForWorkshops) | Suggested 1 Feb 2027; workshop list was empty when checked | Possible, if a time-series or causal workshop appears |
| [UAI 2027](https://www.auai.org/uai2027/important_dates) | **26 Feb 2027**; decision 1 June; Toronto, 16-20 Aug | Good topic fit; tight |
| [ICML 2027 workshops](https://icml.cc/Conferences/2027/Dates) | Suggested **30 Apr 2027**; decisions by 1 June; 5-6 Aug, Rio de Janeiro | **Best first target**; workshop list not out yet |
| NeurIPS 2027 | **Not announced.** 2026 was abstract 4 May, paper 6 May (from a search result for [the 2026 call](https://neurips.cc/Conferences/2026/CallForPapers)) | Main target for the upgraded paper |
| [TMLR](https://jmlr.org/tmlr/) | Rolling; reopens 4 Jan 2027 | **Best archival fit**: [criteria](https://jmlr.org/tmlr/acceptance-criteria.html) are supported claims and some interested readers, not novelty |
| [ICML 2027 main](https://icml.cc/Conferences/2027/CallForPapers) | Abstract 14 Jan, paper 22 Jan 2027; 8 pages; $20 fee | Too soon |
| [KDD 2027 cycle 2](https://kdd2027.kdd.org/research-track-call-for-papers/) | Abstract 18 Jan, paper 25 Jan 2027 | Too soon |
| CLeaR 2027 | Official page gave no dates; an aggregator says the deadline was 16 Nov 2026 [unverified] | Probably closed; consider 2028 |

**Impact factor.** The ML conferences above have none; they are conferences, not journals. The TMLR and JMLR pages I opened state none.
Only one figure came from a page I could open: *Expert Systems with Applications*, **9.4** (2025), on [Manusights](https://manusights.com/journals/expert-systems-with-applications), a third party quoting ScienceDirect. Its fit is weak.
Closer journals are *Machine Learning*, *Data Mining and Knowledge Discovery* and *Journal of Causal Inference*. Their sites refused my requests, so I give **no metric** for them; check Journal Citation Reports.
Most ML workshops do not count as publication, but confirm each one's policy before also sending the work to TMLR.

# 16. Overall recommendation
**Workshop: weak accept after correcting M2 and M3. Main conference: reject in the present form.** The z-score finding is real. The paper needs evidence that people make this mistake, evidence across models, and removal of two claims that my checks do not support.

# Appendix: checks run for this review
One thread each, low priority, usually two at once and briefly three; nothing written to the project except this file. All runs that use `fit_outcome` loaded the code before the 06:30 edit. Plus-minus values are 95% t-intervals over seeds.
1. RevIN losses: `controlled(400000, 1, 1, "next", T=6)`, 6 seeds, polynomial least squares per arm, logistic propensity on shape.
2. Delta and bound: 20,000 rows per dataset, one draw of treatment, 5-fold boosted trees, propensity clipped at 0.02. No interval computed.
3. Tumour: the paper's `fit_outcome`, GRU, 5 seeds, same data seeds; the randomised version redraws the final action uniformly and the outcome from the stored counterfactuals plus the same 1% noise.
4. X5 compression: the paper's `head`, 20 epochs, n = 40,000, 4 seeds, plug-in.
5. X5 head on the z-scored window: n = 80,000, 3 seeds, 20 and 80 epochs, plug-in.
6. X5 boosted trees: n = 80,000, 4 seeds. AIPW: window 1.39 +- 0.26, 16 components 2.53 +- 0.20, with statistics 0.02 +- 0.18 and 0.08 +- 0.24. Plug-in: 2.95, 3.51, 0.84, 1.01. Even with the statistics the plug-in keeps some bias, another reason to report AIPW.
