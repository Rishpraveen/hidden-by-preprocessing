# Hidden by preprocessing: when instance normalisation breaks causal sequence models

**Claim.** Per-window normalisation (z-score, RevIN) deletes level and scale. If level or scale drives both the treatment and the outcome, an *observed* confounder becomes a *hidden* one.

**Origin.** The TCMN prototype z-scores each 3-price path. If the first two prices are equal, a 1% and a 100% late rise look identical; in general the scaled path explains 37% of the variance in the size of a rise (normcausal/motivation.py).
The introduction now opens with this example. **Before submission: the TCMN authors must approve the paragraph and supply their names for the citation.**

## Contributions
1. Exact bias formula for instance-normalised estimators, and for RevIN.
2. Conditions under which normalising is harmless: no level-to-treatment path, no level-to-outcome path, or (RevIN) an affine-equivariant outcome.
3. Doubly robust estimation does not help if both models see normalised input.
4. Two repairs: feed the window statistics back in, or keep the normalised outcome model and give the statistics to the propensity model only.

## Experiments
- E1: controlled simulator with known effects; measured bias against the formula.
- E2: standard tumour-growth benchmark, counterfactual error by confounding strength.
- E3: GRU and Transformer backbones, multiple seeds, confidence intervals.
- E4: semi-synthetic shop sales with a frozen foundation model (done); X5 marketing trial with induced confounding (done).
- E5: CRN-style baseline (done), official Causal Transformer network (done); G-Transformer (later).

- E6: plans of several decisions (done). E7: placebo check that predicts the bias (done). E8: tumour control with a random final decision (done).
- E9: audit of 56 public projects, explore/practice_audit (done; a person must check the six local cases).

- E10: Labor Surplus Areas, a federal rule that assigns by a 24-month mean; true effect zero, nothing simulated (done, explore/natural_data, second estimate in normcausal/lsa_check.py).

## Corrections made on 2026-12-25
- The RevIN formula assumed a loss on the normalised target; the usual loss after de-normalising has factor E[s]^2/E[s^2] <= 1.
- RevIN is not safe just because the outcome moves with level: the effect must also scale with volatility.
- RevIN's tumour error is not shown to come from confounding; the claim was removed.
- The estimated leakage bound is not conservative.

## What would sink it
- E1 bias does not follow the formula.
- E2 shows no practical harm: then the paper is about when RevIN is safe.
- A closer prior paper. Search done 2026-12-25, none found; nearest are listed in paper/literature/REVIEW.md. Repeat before submission.
- X5 permission: no licence found, see paper/X5_PROVENANCE.md.

## Scope decisions
- Drop the RAG demo and the "causal memory" name; neither is supported by evidence.
- New code only, on a local branch. The original repo has no licence, so its authors must agree before release.
- Target: a causal ML or time-series workshop first, then a full paper after E4 and E5.
