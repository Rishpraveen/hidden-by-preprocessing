# Hidden by preprocessing

**Rescaling each input window by its own mean and standard deviation can bias a treatment effect estimate, even when the confounder was measured.**

Time-series models often z-score every window separately, or use RevIN, which does the same and undoes it on the output.
That removes the *level* of the series. If level influenced both who was treated and what happened next, it is a confounder.
It is still in your data, but the model can no longer see it, so an *observed* confounder becomes a *hidden* one.

This repository holds the theory, the experiments and the draft paper: how large the bias is, when there is none, how to detect it, and how to fix it.

- Paper draft: [paper/main.pdf](paper/main.pdf)
- Scope, corrections and open items: [PLAN.md](PLAN.md)

**Contents:** [The problem](#the-problem) · [Try it](#try-it) · [Why the bias appears](#why-the-bias-appears) · [Results](#results) · [What to do about it](#what-to-do-about-it) · [The experiments](#the-experiments) · [Repository layout](#repository-layout) · [Reproduce](#reproduce) · [Data](#data-not-included) · [Limits](#limits) · [Glossary](#glossary)

## The problem

Take two price histories and z-score each one by its own mean and standard deviation (SD):

```text
z = (value − window mean) / window SD
```

| Raw window | Mean | SD | After z-scoring |
|---|---|---|---|
| 100, 100, 101 | 100.33 | 0.47 | −0.707, −0.707, 1.414 |
| 100, 100, 200 | 133.33 | 47.14 | −0.707, −0.707, 1.414 |

A 1% rise and a 100% rise are now the same input. For forecasting this is often useful, because the model can focus on shape.
For causal questions it can be a problem, because decisions often depend on level: doctors treat large tumours, and shops discount slow products.

```mermaid
flowchart LR
    L["Level of the series"] --> A["Treatment"]
    L --> Y["Outcome"]
    A -->|"effect we want"| Y
    L -. "removed by normalisation" .-> M["What the model sees"]
    S["Shape of the series"] --> M
```

To estimate the effect of treatment, the model has to compare treated and untreated units *at the same level*. After normalisation it cannot.

## Try it

This runs in a few seconds after the [setup](#setup). It needs no data and no neural network.

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from normcausal.models import window_stats
from normcausal.sims import controlled

d = controlled(20000, gamma=1, beta=1)          # level drives treatment and outcome; true effect = 1
m, s = window_stats(d.x)                        # the mean and SD of each window
z = (d.x[:, :, 0] - m[:, None]) / s[:, None]    # what a normalised model sees

def effect(F, y=d.y):                           # fit treated and untreated separately, compare predictions
    f = [HistGradientBoostingRegressor(random_state=0).fit(F[d.a == k], y[d.a == k]) for k in (0, 1)]
    return (f[1].predict(F) - f[0].predict(F)).mean()

fixed = np.column_stack([z, m, np.log(s)])
print(f"normalised window only:   {effect(z):.2f}")
print(f"plus mean and log SD:     {effect(fixed):.2f}")
print(f"placebo, normalised only: {effect(z, (m - m.mean()) / m.std()):.2f}   (should be 0)")
```

```text
normalised window only:   1.83
plus mean and log SD:     1.03
placebo, normalised only: 0.82   (should be 0)
```

The true effect is 1. The normalised input reports 1.83, and giving back two numbers per window brings it to 1.03.
The third line is the [placebo check](#check-for-it-the-placebo): it finds the problem without looking at the outcome.

## Why the bias appears

Suppose the outcome depends on the shape of the window, the treatment and the level, where the treatment adds τ and one SD of level adds β.
An estimator that sees only the normalised window converges to

```text
estimated effect = τ + β × Δ
```

- **τ** (tau) is the true effect of the treatment.
- **β** (beta) is how strongly level affects the outcome: the change in outcome for one SD of level.
- **Δ** (delta) is how much higher the level is, in SDs, for treated than for untreated units *with the same normalised window*, on average.

The bias is the product β × Δ, so both links must exist. In the example above, τ = 1, β = 1 and the theory gives Δ = 0.83, which predicts 1 + 1 × 0.83 = 1.83.

| Situation | Window z-score | RevIN |
|---|---|---|
| Level drives treatment and outcome | Biased by β × Δ | Biased, unless the last row applies |
| Neither level nor scale drives treatment, for example in a randomised trial | No bias | Can still misstate the effect if it does not scale with the window SD |
| Neither level nor scale affects the outcome | No bias | Not safe in general, because RevIN adds the level back to its prediction |
| Outcome moves one-for-one with level, *and* the effect is proportional to the window SD | Biased if level drives treatment | No bias |

Three further results:

- **Doubly robust estimation does not help** if both of its models see only the normalised window. Neither has the confounder.
- **The RevIN bias depends on the training loss.** Squared error on the normalised target enlarges the bias. Squared error after undoing the normalisation, as in the public RevIN and PatchTST code, shrinks it.
- **The bias grows with the number of decisions** when treatment is chosen repeatedly in response to level. In our simulation it grew more slowly than the effect itself, from 119% of it for one decision to 87% for four.

Proofs are in the [paper](paper/main.pdf). The formulas are in [`normcausal/theory.py`](normcausal/theory.py) and [`normcausal/sequence.py`](normcausal/sequence.py), and are checked without neural networks in [`tests/test_core.py`](tests/test_core.py).

## Results

Error in the estimated average effect, with a normalised window alone and with the window mean and log SD added. Zero is perfect.

| Study | True effect | Error, normalised only | Error, with the two statistics |
|---|---|---|---|
| Controlled simulator (GRU) | 1 | +0.78 (theory: +0.83) | +0.04 |
| Four decisions in a row (GRU) | 2.8 | +2.36 (theory: +2.43) | −0.01 |
| Tumour growth (GRU), % of maximum volume | −0.18 | +0.31 | +0.02 |
| Federal unemployment rule (linear model), percentage points | 0 | +3.48 | −0.13 |
| Federal unemployment rule, frozen Chronos-Bolt embeddings | 0 | +3.28 | −0.14 |
| Shop sales (GRU), log units | 0.2 | +0.434 | −0.005 |
| Marketing trial (GRU, doubly robust), percentage points | 3.3 | +1.29 | −0.30 |
| Marketing trial, frozen Chronos-Bolt embeddings (doubly robust) | 3.3 | +2.64 | +0.05 |

The simulated and induced studies are means over seeds (five, or ten for the frozen marketing-trial run) at confounding strength γ = 1, or 8 on the tumour benchmark's own scale. The unemployment rows are single estimates on real data. Rows are plug-in or regression estimates unless marked. Intervals and all other settings are in the paper and in `results/`.

![Measured and predicted bias in the controlled simulator](results/fig_controlled.png)

*Controlled simulator, GRU. Lines are the bias predicted by theory and points are measured (five seeds, 95% intervals). Red and orange: normalised input. Green: the same input with the two statistics. Blue: global scaling.*

## What to do about it

Before normalising windows in a causal analysis, ask: **did the decision depend on the level or the variability of the series?** If it did, or might have:

1. **Give the statistics back.** Pass the window mean and log SD to the model beside the normalised window. Nothing is lost then, because the raw window can be rebuilt.
2. **Or give them only to the propensity model** (the one that predicts treatment) and use a doubly robust estimator. This suits a frozen forecaster that you cannot retrain. It relies on the propensity model being right.
3. **Or scale globally**, with one mean and SD from the training set. This keeps differences in level between units. In the controlled simulator it left a small error of about 0.1 on a true effect of 1.

If the statistics sit beside hundreds of embedding features, the model may ignore them. We reduced the embeddings to 16 principal components first.

### Check for it: the placebo

Treatment cannot change the past, so its true effect on the *pre-treatment level* is zero. Run your usual estimator with that level as the outcome.
A result away from zero is confounding that your input hides. You need no outcome data for this.

Multiplying the result by the slope of the outcome in level also predicts the size of the bias. In our simulated and shop-sales runs, the prediction was within 0.07 of the actual bias. It assumes that level acts additively, and it can miss: for one of the eight pretrained models tried so far, it predicted 0.4 points where the bias was 1.3.
The check tells you nothing about a model that is given the level, because that model passes by construction.

## The experiments

| Study | What is real and what is simulated | What it is for |
|---|---|---|
| **Controlled simulator** | All simulated, effects known | Tests the formulas against trained GRUs and Transformers |
| **Plans of several decisions** | All simulated | Shows how the bias grows when treatment is repeated and changes later levels |
| **Tumour growth** | Standard simulated benchmark in this field; treatment depends on tumour size | Four networks, including a CRN-style model and the published Causal Transformer network. A control run with a random final decision separates confounding from other errors |
| **Federal unemployment rule** | All real | The US Department of Labor lists areas by their mean unemployment over 24 months, which is exactly what normalisation deletes. The outcome is measured *before* the list takes effect, so the true effect is zero |
| **Grocery coupons** | All real | Same idea with a retailer's campaigns. Not a clean zero: even raw input shows some error |
| **Shop sales** | Real sales histories and outcomes; simulated treatment with an added effect of 0.2 | Compares a trained GRU with a frozen pretrained forecaster |
| **Marketing trial (X5)** | Real customers, messages and purchases; confounding induced by dropping customers | Tests recovery of a real, non-zero trial effect |
| **Job training (NSW)** | All real | Inconclusive: every interval for the difference includes zero |

Side studies in `explore/`:

- **[Practice audit](explore/practice_audit/REPORT.md).** Of 56 public projects that estimate effects from time series, 38 used pooled scaling. Six normalised each window or series without passing the statistics on. So this happens, but it is not standard practice.
- **[Natural data](explore/natural_data/REPORT.md).** The unemployment and grocery studies, with a [design](explore/natural_data/DESIGN.md) written before any estimate.
- **[General theory](explore/theory_general/REPORT.md).** The same argument for other invariances, such as rotation.
- **[Pretrained model sweep](explore/fm_sweep/results).** In progress and not yet in the paper. Of 27 pretrained set-ups tested, 19 give the same embedding (relative change below 0.1%) when a series is shifted or rescaled. The effect bias has been measured for eight models so far.

## Repository layout

```text
normcausal/            the package: one module per study
  sims.py              simulators with known effects (controlled, tumour growth)
  theory.py            predicted bias
  models.py            input encodings, networks, training, doubly robust estimator (AIPW)
  run.py               controlled and tumour experiments
  sequence.py          plans of several decisions
  placebo.py           placebo check
  leakage.py           how much of the level the normalised window still reveals
  retail.py  x5*.py  nsw.py  lsa_check.py    studies on real data
  ct_official.py       published Causal Transformer network
  analyse.py  paper_tables.py  fm_summary.py  tables and figures from results/
results/               saved CSV output, tables and figures
paper/                 LaTeX source, PDF, generated tables, literature search, X5 data notes
explore/               side studies (see above) and an automated critical review of an earlier draft
tests/                 checks of the simulators, estimators and formulas
```

The input encodings have the same names in the code and in the CSV files:

| Name | Input to the model |
|---|---|
| `global` | Scaled by the training-set mean and SD |
| `instance` | Each window z-scored by its own mean and SD |
| `revin` | As `instance`, with the output mapped back; loss on the normalised target |
| `revin-denorm` | As `revin`, with the loss after mapping back (the usual choice) |
| `instance+stats` | `instance` plus the window mean and log SD: the main repair |

## Reproduce

### Setup

You need [uv](https://docs.astral.sh/uv/) and Python 3.12. Run everything from the repository root.
The experiment commands write to `results/` and replace the saved files there.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt     # requirements.lock has the exact versions
python -m pytest -q
```

### Without any downloads

```bash
python -m normcausal.motivation                                                   # how much of a price rise survives z-scoring
python -m normcausal.run controlled --backbone gru --seeds 5 --workers 5          # also: --backbone transformer
python -m normcausal.run controlled --denorm --backbone gru --seeds 5 --workers 5 # RevIN with the usual loss; also transformer
python -m normcausal.run tumour --backbone gru --seeds 5 --workers 5              # also: transformer, crn
python -m normcausal.run tumour --denorm --backbone gru --seeds 5 --workers 5     # also: transformer
python -m normcausal.tumour_control                                               # final decision by policy or at random
python -m normcausal.sequence --seeds 5 --workers 6                               # plans of several decisions
python explore/theory_general/check.py                                            # numerical checks of the general theory
```

To try a single job first, add `--smoke --out /tmp/smoke.csv` to a `normcausal.run` command.

### With data

Put the files in place first (see [Data](#data-not-included)). The order matters within each block.

```bash
# Shop sales: needs data/retail.parquet
python -m normcausal.retail --build                                 # windows and embeddings; downloads Chronos-Bolt
python -m normcausal.retail --encoder chronos
python -m normcausal.retail --encoder gru --n 8000
python -m normcausal.placebo                                        # uses the windows built above

# Marketing trial: needs data/x5/
python -m normcausal.x5_prepare                                     # weekly spending and balance checks
python -m normcausal.x5 --embed
python -m normcausal.x5 --encoder chronos --n 80000 --seeds 10
python -m normcausal.x5 --encoder gru --n 40000 --seeds 5 --workers 6
python -m normcausal.x5_randomisation                               # is treatment predictable? it should not be
python -m normcausal.leakage                                        # needs the shop-sales windows too

# Job training: needs data/nsw/
python -m normcausal.nsw

# Causal Transformer: needs a checkout of its repository, with the path in CT_REPO
python -m normcausal.ct_official --epochs 40

# Federal unemployment rule, second estimate: needs data/natural/lsa/panel.parquet
python -m normcausal.lsa_check
```

The table for the last command is built by `get_laus.py` and then `prep_lsa.py` in `explore/natural_data/src/`. These scripts also need `openpyxl`, `xlrd` and `pyreadr`, which are not in `requirements.txt`. The steps are in the [natural data report](explore/natural_data/REPORT.md#rerun).

### Tables and paper

```bash
python -m normcausal.analyse                     # summary tables and figures from results/*.csv
python -m normcausal.paper_tables                # LaTeX tables, so no number is copied by hand
cd paper && tectonic main.tex
```

> **Known issue:** `paper_tables` currently stops at the marketing-trial table with "a configuration appears twice", because it also picks up `results/x5_placebo.csv`. Until this is fixed, move that file out of `results/` while the command runs, then move it back.

## Data (not included)

| Data | Source | Where it goes |
|---|---|---|
| Online Retail II | [UCI repository](https://archive.ics.uci.edu/dataset/502) | Both sheets combined and saved as `data/retail.parquet` |
| NSW, CPS, PSID | [Rajeev Dehejia's page](https://users.nber.org/~rdehejia/data/) | `data/nsw/`: `nswre74_treated.txt`, `nswre74_control.txt`, `cps_controls.txt`, `psid_controls.txt` |
| X5 RetailHero | [scikit-uplift-data](https://github.com/maks-sh/scikit-uplift-data), release `x5-v1` | `data/x5/`: `purchases.csv.gz`, `uplift_train.csv.gz`, `clients.csv.gz` |
| Labor Surplus Areas | Lists from dol.gov, unemployment from BLS via DBnomics (ODbL), poverty from Census SAIPE | `data/natural/lsa/`; steps in the [natural data report](explore/natural_data/REPORT.md) |

**X5:** we found no licence for these data. Do not redistribute them. See [paper/X5_PROVENANCE.md](paper/X5_PROVENANCE.md).

## Limits

- This is a draft and has not been peer reviewed.
- Treatment is simulated, or confounding is induced, in every study except the unemployment rule, the grocery coupons and job training. In the first two of these the true effect is zero, so they show bias but not recovery of a real effect. The third is inconclusive.
- The repair works only as well as the model uses the two statistics. In one check of the unemployment study, a tree model still left an error of 0.59 points, against 3.27 without them.
- The RevIN formula assumes that the window SD is unrelated to level. That fails in the unemployment data, and there the formula does not predict the poverty result.
- On tumour growth, RevIN's error is not shown to come from confounding.
- One AI reader classified the projects in the practice audit and screened the literature. A person still has to check the key cases.

## Glossary

| Term | Meaning here |
|---|---|
| **Window** | The stretch of history the model receives for one unit |
| **Level, scale** | The mean and the standard deviation of a window |
| **Shape** | What is left after subtracting the mean and dividing by the SD |
| **Confounder** | Something that affects both the treatment and the outcome |
| **RevIN** | Reversible instance normalisation: z-score the window, predict, then undo the scaling on the output |
| **Propensity** | The probability of being treated, given what is known beforehand |
| **Plug-in** | Predict the outcome with and without treatment, and average the difference |
| **AIPW, doubly robust** | Combines an outcome model with a propensity model; right if either one is right |
| **Frozen embedding** | The output of a pretrained model that is used as it is, without retraining |
| **Tumour growth** | A tumour is an abnormal lump of cells that can keep growing. Here it is simulated, not patient data. Each simulated patient has a tumour volume that changes daily, larger tumours are more likely to be treated (chemotherapy, radiotherapy or both), and the outcome is the next day's volume. Tumour size is therefore the level, and a confounder |
| **τ** (tau) | The true effect of the treatment |
| **β** (beta) | Strength of the link from level to outcome: the change in outcome for one SD of level |
| **Δ** (delta) | Average gap in level, in SDs, between treated and untreated units with the same normalised window |
| **γ** (gamma) | Strength of the link from level to treatment in the simulations |

## Credits

The question came from the [TCMN prototype](https://github.com/Reyaz20/TemporalCausalMemoryNetworks); none of its code is included.
The tumour simulator follows Geng et al. (2017), with constants and treatment policy taken from the MIT-licensed [CausalTransformer](https://github.com/Valentyn1997/CausalTransformer) code.
