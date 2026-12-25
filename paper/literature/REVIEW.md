# Literature review: window normalisation and treatment effects

Searched 2026-12-25. **Question:** has anyone shown that per-window normalisation (z-score, RevIN) can remove an observed confounder and bias a treatment effect estimate?

**Answer:** no such paper was found. Four papers come close and change how ours must be framed (grade A below).

## 1. Sources, graded
| Grade | Authors, year | Short title | Access | Link |
|---|---|---|---|---|
| A | Schulte 2025 | pretrained representations for confounding adjustment (ICML) | open | [2506.14329](https://arxiv.org/abs/2506.14329) |
| A | Melnychuk 2024 | representation-induced confounding bias (ICLR) | open | [2311.11321](https://arxiv.org/abs/2311.11321) |
| A | Zmysłowski 2026 | lessons from tumour growth simulation (NeurIPS workshop) | open | [2611.39029](https://arxiv.org/abs/2611.39029) |
| A | Bai 2026 | forecasting associations, not interventions | open | [2610.31869](https://arxiv.org/abs/2610.31869) |
| B | Phan 2026 | raw-routed adapters; normalisation strips regime cues | open | [2609.39445](https://arxiv.org/abs/2609.39445) |
| B | Ennadir 2026 | be wary of your time series preprocessing | open | [2602.17568](https://arxiv.org/abs/2602.17568) |
| B | Liu 2022 | non-stationary Transformers; over-stationarisation | open | [2205.14415](https://arxiv.org/abs/2205.14415) |
| B | Ahmed 2025 | normalisation and zero-shot forecasting | open | [2512.02833](https://arxiv.org/abs/2512.02833) |
| B | Berthelier 2026 | role of RevIN | open | [2603.11869](https://arxiv.org/abs/2603.11869) |
| B | Vilhes 2026 | normalisation in causal (no-leakage) models | open | [2606.09954](https://arxiv.org/abs/2606.09954) |
| B | Huang 2024 | balancing for counterfactuals over time (ICML) | open | [2408.08815](https://arxiv.org/abs/2408.08815) |
| B | Hong 2026 | can temporal foundation models recover causal response | open | [2611.15009](https://arxiv.org/abs/2611.15009) |
| B | Shimizu 2026 | econometrics with pretrained embeddings | open | [2607.17378](https://arxiv.org/abs/2607.17378) |
| B | Imai 2019 | when to use unit fixed effects | publisher | [10.1111/ajps.12417](https://doi.org/10.1111/ajps.12417) |
| B | Kim 2020 | causal graphs of fixed and random effects | publisher | [10.1111/bmsp.12217](https://doi.org/10.1111/bmsp.12217) |
| B | Rafla 2022 | uplift evaluation; independence test on X5 | open | [10.1007/978-3-031-01333-1_20](https://doi.org/10.1007/978-3-031-01333-1_20) |
| B | Connolly 2023 | experimental design; uses X5 as trial data (ICML) | open | [2306.05484](https://arxiv.org/abs/2306.05484) |
| C | Melnychuk 2025 | orthogonal representation learning | open | [2502.04274](https://arxiv.org/abs/2502.04274) |

A = changes our claims, B = supporting, C = context.

## 2. What the grade A papers mean for us
- **Schulte et al.** define when a pretrained representation is valid for adjustment ("P-validity") and assume it holds. Our Proposition 1 is that condition applied to `Z = N(X)`, so it is **not new**. Ours is a common, concrete case where the assumption fails, with the size of the bias. They study images and text, not time series or normalisation.
- **Melnychuk et al.** bound the bias from low-dimensional *learned* representations. Ours is fixed preprocessing, with a closed form.
- **Zmysłowski et al.** use the same tumour simulator. In their Table 3 (masked additive models), moving the output from global scale to RevIN scale raises error from 2.75% to 8.32% under random plans, but *lowers* it from 4.85% to 3.61% under the usual sliding plans. They do not discuss confounding, and other explanations are possible. It supports our point that standard evaluation can hide the problem.
- **Bai** derives a closed-form confounding gap for foundation models queried with a future covariate path. There the confounder is not used; here normalisation removes it.

## 3. What remains ours
1. The closed-form bias for z-scoring and RevIN, including the different plug-in and AIPW forms.
2. The condition under which RevIN is harmless.
3. The leakage bound that can be checked before outcomes are used. (Its ingredients are standard; the use is new as far as we found.)
4. The two-statistic repair for treatment effects. Phan et al. use a similar idea, raw statistics beside a normalised backbone, for routing in forecasting.
5. Evidence on real trial data and a frozen forecaster.

## 4. Method
- OpenAlex (title and abstract) and arXiv: 22 queries, plus forward citations of 3 papers: 415 unique records (`search.py`, `queries.csv`, `hits.csv`).
- Second round, from wording and papers found in the first: 7 queries, forward citations of 5 papers: 253 records, 237 new (`search_round2.py`, `queries_round2.csv`, `hits_round2.csv`).
- Semantic search: 4 queries in Lacuna (machine learning), 2 in Wiley Scholar Gateway (statistics, social science).
- All 652 titles were screened, then the abstracts of about 25. Full texts of 10 close papers were searched for normalisation and confounding terms.
- Terms covered: instance/window/series normalisation, z-score, ipsatisation, person-mean centring, fixed effects, residual confounding from preprocessing, pretrained embeddings.

## 5. Limits
- One screener (an AI assistant), so no second-reader check. Google Scholar, Scopus and Web of Science were not searched.
- English queries only.
- A paper that has this result under different wording and is not in the citation chains above could be missed. Repeat the search just before submission: the closest papers are only weeks old.
