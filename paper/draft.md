# Hidden by Preprocessing: Instance Normalisation Can Turn Observed Confounders into Hidden Ones

*Working draft. Sections marked PENDING have no final numbers yet.*

## 1. Problem
Sequence models commonly rescale each input window by its own mean and standard deviation, and RevIN restores
them on the output. For forecasting this handles distribution shift. For treatment effects it can fail: if a
decision-maker reacts to the level of a series, and level also affects the outcome, level is a confounder. It is
in the dataset, but the model never sees it.

## 2. Setup
Window X = m + s z, with m, s the window mean and standard deviation and z = N(X) the normalised window.
Treatment A is binary, potential outcomes Y(0), Y(1). Assume consistency, overlap, and no unobserved confounding
given the raw window: Y(a) independent of A given X. Target: ATE = E[Y(1) - Y(0)].

## 3. Results
**Proposition 1 (what is adjusted for).** A model that sees only z estimates
E_z[ E[Y | A=1, z] - E[Y | A=0, z] ]. This equals the ATE for every outcome law only if treatment is independent
of (m, s) given z. The raw window satisfies ignorability; the normalised window need not.

**Proposition 2 (additive level effect).** Let l be the standardised level, independent of z, with
Y = g(z) + tau A + beta l + noise. Then bias = beta D, where D = E_z[ E[l | A=1, z] - E[l | A=0, z] ].
It is zero if beta = 0 or if level does not drive treatment.

**Proposition 3 (RevIN).** Let Y = m + s (g(z) + tau A) + c beta l + noise, with s independent of (l, z, A).
- beta = 0: the outcome is affine-equivariant and RevIN is unbiased, even under strong level-based treatment.
- Plug-in, squared loss on (Y - m)/s: bias = c beta D E[s] E[1/s]. By Jensen E[s]E[1/s] >= 1.
- AIPW with a propensity that sees only z: bias = c beta D. The correction removes the Jensen factor, not the
  confounding. *This case was derived after pilot results disagreed with the plug-in formula; it was then checked
  by a simulation that uses no neural networks.*

*Proof sketch.* The normalised target is g + tau A + c beta l / s, whose regression on (a, z) is
g + tau a + c beta E[1/s] E[l | a, z]. Multiply by s and average. For AIPW, the residual given (a, z) averages
c beta E[l | a, z] (1 - E[s]E[1/s]); adding it leaves c beta E[l | a, z].

**Corollary (double robustness does not help by itself).** It needs one correct nuisance *given a sufficient
adjustment set*. If both models see only z, neither is.

**Repairs.** (a) Give the model (m, log s); the map X to (z, m, s) is invertible, so nothing is lost.
(b) Keep a normalised outcome model and give the statistics to the propensity model only: consistent by double
robustness when that propensity is correct and overlap holds.

## 4. Experiments
1. Controlled simulator: results/table_controlled.csv, results/fig_controlled.png. GRU 5 seeds, Transformer 3 seeds.
   Both follow the formula; repair (b) is only partial under strong confounding (Transformer, RevIN: 5.4 to 1.1).
2. Tumour growth: results/table_tumour.csv, results/fig_tumour.png. GRU, Transformer, CRN-style; 5 seeds each.
3. Online Retail II, real histories and real next-week outcomes, simulated assignment, true effect 0.2, 5 seeds,
   frozen Chronos-Bolt with trained heads, plug-in bias at gamma = 1 (95% interval):
   unadjusted 1.062 (0.015); Chronos only 0.418 (0.024); RevIN-style target -0.032 (0.021);
   with statistics -0.002 (0.018). Repair (b), AIPW: 0.009 (0.036). Trained GRU (n = 8000): z-score 0.434 (0.066);
   with statistics -0.005 (0.053).
   RevIN is nearly harmless here: level is almost uncorrelated (-0.06) with the RevIN-normalised outcome.
4. Official Causal Transformer network code on tumour growth (results/tumour_ct_official.csv): PENDING.
5. NSW job training, real treatment with a randomised benchmark (normcausal/nsw.py, results/table_nsw.csv).
   Design fixed before any estimate was seen. **Inconclusive**: with linear learners normalised earnings give a
   larger error than earnings with statistics; with boosted trees they do not, and every interval for the
   difference includes zero in the 60-draw pilot. The final 200-draw bootstrap agrees:
   every interval for the difference still includes zero.
6. X5 RetailHero (normcausal/x5.py): real SMS treatment, real purchases, 16 weeks of real history, 200,039 clients.
   Trial effect +3.3 points (se 0.22). Confounding induced by RCT rejection sampling (Keith et al. 2023), so only
   unit selection is artificial. The source does not state that treatment was randomised; pre-message covariates
   are balanced (joint F test p = 0.53). An apparent imbalance in "ever redeemed" came from redemptions dated
   after the message, so it is post-treatment and excluded. Results PENDING.
7. Leakage diagnostic (results/table_leakage.csv): held-out R^2 of level predicted from the normalised window is
   0.00 in the controlled simulator, 0.56 tumour growth, 0.63 Online Retail, 0.91 X5. Proposition 2 assumes level is
   independent of shape; where shape reveals level, as with zero-spend weeks, less bias is possible.

## 5. Limitations
- The only study with naturally occurring treatment selection (NSW) is inconclusive: 100 to 146 treated men after
  trimming, and a history window of just two years. X5 has real treatments but induced
  selection; the remaining experiments simulate assignment.
- On tumour growth, plain global scaling is usually the most accurate choice, better than our repair (a).
- Repair (b) keeps visible bias under strong confounding at n = 4000.
- The CRN-style model is our re-implementation, without the original hyperparameter search.
- Statistics concatenated to a large embedding can be ignored in practice. On the retail data, 2 statistics beside
  768 embedding features left most of the bias until the embedding was compressed.
- Retail intervals cover treatment assignment and fold splits, not resampling of the shop.

## 6. Related work (to expand)
- Keith et al. (TMLR 2023, arXiv 2307.15176): RCT rejection sampling, used for X5.
- Melnychuk, Frauen, Feuerriegel (ICLR 2024, arXiv 2311.11321): representation-induced confounding bias from
  *learned* representations. Ours is a fixed, very common preprocessing step with a closed form. Closest work.
- Kim et al. (ICLR 2022): RevIN. "On the Role of Reversible Instance Normalization" (arXiv 2603.11869): forecasting critique.
- "Does Normalization Choice Matter for Causal Large Time-Series Models?" (arXiv 2606.09954): *causal* there means no
  future leakage, not treatment effects.
- Causal Transformer (arXiv 2204.07258), G-Transformer (arXiv 2405.21012), CRN (arXiv 2002.04083).
