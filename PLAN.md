# Hidden by preprocessing: when instance normalisation breaks causal sequence models

**Claim.** Per-window normalisation (z-score, RevIN) deletes level and scale. If level or scale drives both the treatment and the outcome, an *observed* confounder becomes a *hidden* one.

**Origin.** The TCMN prototype does this: it z-scores each 3-price path, so a 1% and a 100% late price rise look identical.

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

## What would sink it
- E1 bias does not follow the formula.
- E2 shows no practical harm: then the paper is about when RevIN is safe.
- A closer prior paper. Search done 2026-12-25, none found; nearest are listed in paper/literature/REVIEW.md. Repeat before submission.
- X5 permission: no licence found, see paper/X5_PROVENANCE.md.

## Scope decisions
- Drop the RAG demo and the "causal memory" name; neither is supported by evidence.
- New code only, on a local branch. The original repo has no licence, so its authors must agree before release.
- Target: a causal ML or time-series workshop first, then a full paper after E4 and E5.
