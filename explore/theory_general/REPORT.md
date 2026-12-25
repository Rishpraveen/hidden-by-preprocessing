# From window normalisation to invariance: theory, novelty, and flaws in the current paper

Every numerical statement is reproduced by `check.py` (25 s, 2 threads, no neural networks).
Labels: **KNOWN** (in the literature), **TRIVIAL** (definitions rearranged), **NEW?** (not found in our search; elementary proof).

## 0. Summary
- A clean general theorem exists (Theorems 1 and 2). Its core is the omitted-variable-bias formula of Chernozhukov et al. applied to an
  *observed* variable that the architecture deletes. The symmetry reading, the equivariant part and the augmentation result are NEW?, but short.
- Three things in the current paper should change: Prop. 3(b) uses a loss that standard RevIN does not use, and the usual loss reverses the
  direction; "RevIN is safe when the outcome moves one-for-one with level" is false; the leakage bound is loose and, when estimated, not conservative.
- The most useful product is practical: a bound that is nearly exact on the paper's own data, and a one-line change of loss for RevIN.

## 1. Setting
`X` raw covariates, `Y(a) _||_ A | X`, `e(X)=P(A=1|X)` in `[c,1-c]`, `mu_a(X)=E[Y(a)|X]` square integrable. A group `G` acts on the
covariate space; `Z=N(X)` is a maximal invariant (constant on orbits, different on different orbits). Every G-invariant network is a function of `Z`.
Where the action is free, `X` is equivalent to `(U,Z)` with orbit coordinate `U` in `G`; for windows `U=(m,s)`. Nothing below needs a free action
(rotations of symmetric images are not free): "given `X`" replaces "given `(U,Z)`". Write `e_Z=E[e(X)|Z]=P(A=1|Z)`,

`tau_Z = E_Z{E[Y|1,Z]-E[Y|0,Z]}`, `alpha = A/e(X)-(1-A)/(1-e(X))`, `alpha_Z = A/e_Z-(1-A)/(1-e_Z)`.

## 2. Theorem 1 (price of invariance)
**(1) Identity.** `tau_Z - tau = E[ Cov(mu_1,e(X)|Z)/e_Z + Cov(mu_0,e(X)|Z)/(1-e_Z) ]`.

**(2) Sharp worst cases, computed from (X,A) before outcomes are used.**
- (a) Let `H^2 = E[Var(mu_A(X)|A,Z)]`. Then `|tau_Z-tau| <= P H`, `P^2 = E[1/{e(X)(1-e(X))}] - E[1/{e_Z(1-e_Z)}]`.
- (b) If the omitted part is common to both arms, `mu_a = q_a(Z)+h(X)`, then `|tau_Z-tau| <= Q sqrt(E Var(h|Z))`, `Q^2 = E[Var(e(X)|Z)/{e_Z(1-e_Z)}^2]`.
- (c) If `0<=mu_a<=1`, then `|tau_Z-tau| <= W = E[ |e(X)-e_Z| / {2 e_Z(1-e_Z)} ]`.

Each is attained by some outcome law in its class, and `P`, `Q`, `W` are zero iff `e(X)` is a function of `Z`.

**(3) No invariant network escapes.** For any invariant feature `phi(X)`, `P_phi >= P`. A bigger or better trained invariant network does not lower the worst case.

**(4) Augmentation is the same as normalisation.** Let `G` be compact and train an outcome model by squared loss on `(gX,A,Y)`, `g` uniform (Haar) on `G`,
independent of the data. The population minimiser is `E[Y|A,Z]`, so the plug-in limit is `tau_Z`.

**(5) Minimal repair.** For harmlessness under every outcome law, a feature `c(X)` added to `Z` suffices iff `e(X)` is a function of `(Z,c)`.
One scalar, `c=e(X)`, always suffices, whatever the dimension of `G`.

*Proof.* (1) `E[Y|1,Z]=E[e mu_1|Z]/e_Z`, so `E[Y|1,Z]-E[mu_1|Z]=Cov(mu_1,e|Z)/e_Z`; likewise arm 0 gives `-Cov(mu_0,e|Z)/(1-e_Z)`. Subtract, average.
(2a) `tau=E[alpha mu_A]`, `tau_Z=E[alpha_Z mu_A]`. Bayes' rule gives `E[1/e(X)|A=1,Z]=1/e_Z`, so `alpha_Z=E[alpha|A,Z]`. Hence
`tau_Z-tau = -E[(alpha-alpha_Z)(mu_A-E[mu_A|A,Z])]`. Apply Cauchy-Schwarz; `E(alpha-alpha_Z)^2=E alpha^2-E alpha_Z^2=P^2` by projection. Equality at
`mu_A` proportional to `alpha_Z-alpha`. (2b) By (1) the bias is `E[(h-E[h|Z])(e-e_Z)/{e_Z(1-e_Z)}]`; Cauchy-Schwarz, equality at `h` proportional to
`(e-e_Z)/{e_Z(1-e_Z)}`. (2c) The bias is `E[(e-e_Z)(mu_1/e_Z+mu_0/(1-e_Z))]`, maximal at `mu_1=mu_0=1{e>e_Z}`, and `E[(e-e_Z)^+|Z]=E[|e-e_Z||Z]/2`.
Zero iff `e=e_Z` is immediate. (3) `phi` is a function of `Z`, so `alpha_phi` is a further projection and `E alpha_phi^2<=E alpha_Z^2`.
(4) Given `Z`, `gX` is uniform on the orbit whatever `(X,A,Y)`, so `gX _||_ (A,Y) | Z` and `E[Y|A,gX]=E[Y|A,Z]`.
(5) Apply (2) with `(Z,c)` in place of `Z`. QED

**Checked** on all 81 three-level 2x2 images under rotation (24 orbits of size 1, 2, 4), 200 random laws: exact to 1e-10.

**Counterexamples to stronger claims**
- "The maximal invariant has the smallest bias among invariant features" is false for a given outcome: a random coarser feature was closer to the
  truth in 37% of 2,000 random laws. Only the worst case is ordered.
- (4) fails for partial augmentation (small rotations, limited jitter) and has no exact form for shifts and rescalings, whose group is not compact.
- `Q` and `W` are stated for a fixed `Z`; the ordering in (3) is proved for `P` only.

**Labels.** (1), (2a): KNOWN. Chernozhukov, Cinelli, Newey, Sharma, Syrgkanis (arXiv 2112.13398), Theorem 2 and Remark 3, give the same formula and the same
"gain in precision" term for an unobserved confounder. The iff is balancing-score theory (Rosenbaum and Rubin 1983) and P-validity (Christgau et al.,
arXiv 2402.12980; Schulte et al.). (2b), (2c): special cases by standard arguments; not found in this form. (3): TRIVIAL once stated, useful to say. (4): NEW?,
three lines. (5): KNOWN (Rosenbaum and Rubin: the propensity is the coarsest balancing score).

**Weaker than a balancing score.** For a restricted outcome class less is enough: a prognostic score for both arms (Hansen 2008), or a deconfounding score
(D'Amour and Franks, arXiv 2104.05762). By (1) the exact need is only that the two conditional covariances cancel on average; that depends on `Y` and cannot be
checked before outcomes are used. KNOWN.

## 3. Theorem 2 (symmetry conditions; generalises the RevIN result)
Let `G` act on outcomes by `y -> a(X)+b(X)y`, `b>0`, both known from the orbit position (RevIN: `a=m`, `b=s`). The equivariant estimator regresses
`V=(Y-a)/b` on `(A,Z)` with loss weights `w(X)`, giving `f_a(Z)`, and reports the mean of `b(f_1-f_0)`. "Equivariant outcome" means
`mu_a(X)=a(X)+b(X)g_a(Z)` **in both arms**.

| Estimator | Unbiased for every outcome law iff | Unbiased for every policy iff |
|---|---|---|
| Adjust for `Z` | policy is G-invariant | both `mu_a` are G-invariant |
| Equivariant plug-in, unweighted | (invariant policy is **not** enough) | both `mu_a` are G-equivariant |
| Equivariant plug-in, weights `w=b` | sufficient: policy G-invariant | sufficient: both `mu_a` G-equivariant |
| AIPW, equivariant outcome model, propensity `e_Z` | sufficient: policy G-invariant | sufficient: both `mu_a` G-equivariant |

The last two rows are a double robustness in terms of symmetry: safe if the **policy is invariant or the outcome is equivariant**.
Under an invariant policy (for example a randomised trial) the unweighted equivariant plug-in has bias
`-E[Cov(b, d_1-d_0 | Z)]`, `d_a=(mu_a-a)/b`.

*Proof.* Row 1, first cell: Theorem 1. Second cell: sufficiency from (1). Necessity: take `e=p+eta k(X)`, `k` bounded, `E[k|Z]=0`. Then `e_Z=p` and the bias is
`eta E[k(mu_1/p+mu_0/(1-p))]`. If it is zero for all `k`, `mu_1/p+mu_0/(1-p)` is a function of `Z`; two values of `p` give this for each `mu_a`.
Row 2, second cell: if equivariant, `E[V|A=a,X]=g_a(Z)`, so `f_a=g_a` for any policy and any weights. Necessity: centre `d_a` given `Z`; for the same `e` the bias is
`eta E[E[b|Z] k (d_1/p+d_0/(1-p))] - E[b(d_1-d_0)]`. It must vanish for all small `eta` and all `k`, so the first factor vanishes for two values of `p`, hence `d_1=d_0=0`.
First cell: if `e=e_Z`, `f_a=E[d_a|Z]`, and subtracting `E[b d_a]` gives the stated covariance. Row 3: with `w=b` and `e=e_Z`, `f_a=E[mu_a-a|Z]/E[b|Z]`,
so `E[b f_a]=E[mu_a-a]`. Row 4: the AIPW bias is `E[(e-e_Z){(mu_1-M_1)/e_Z+(mu_0-M_0)/(1-e_Z)}]` with `M_a=a+b f_a`; zero if `e=e_Z` or `M_a=mu_a`. QED

**Checked** exactly on a library-size example (counts `x=u z`, `u` in {1,2,5}).
**Labels.** Row 1 KNOWN/TRIVIAL. Rows 2 to 4 NEW? as symmetry statements; the AIPW step is the standard mixed-bias product. The `b`-weighted loss is NEW? here,
a simple consequence that changes practice.

### RevIN: the loss scale decides the direction of the error
With `Y=m+s{g(Z)+tau_0 A}+c beta l+eps` and `s _||_ (l,Z,A)`, training with weights `s^k` on the normalised residual gives level bias
`c beta Delta * E[s]E[s^(k-1)]/E[s^k]`.

| Loss | k | Factor | Simulator (log-sd 0.5) | Simulated / theory at gamma=1 |
|---|---|---|---|---|
| squared error on normalised target (paper's code) | 0 | `E[s]E[1/s] >= 1` | 1.284 | 5.318 / 5.332 |
| normalised, weighted by `s` | 1 | 1 | 1 | 4.145 / 4.152 |
| squared error after de-normalisation (RevIN and PatchTST code) | 2 | `E[s]^2/E[s^2] <= 1` | 0.779 | 3.235 / 3.234 |

The same factors multiply an **additive** treatment effect in a randomised trial: true effect 1 is estimated as 1.282, 0.998 and 0.777.

## 4. When does deleting the orbit coordinate pay?
Compare efficient estimators with the outcome's orbit part of size `H=eta/sqrt(n)` and noise variance `sigma^2`. By Hahn's bound (1998), keeping `X` gives
`n MSE = sigma^2 E alpha^2 + V`; deleting `U` gives at worst `sigma^2 E alpha_Z^2 + V + eta^2 P^2`, with the same `V` (variance of the conditional effect) in the limit. Since
`P^2=E alpha^2-E alpha_Z^2`, deleting is better in the worst case **iff `H < sigma/sqrt(n)`**, whatever the policy. The same number `P^2` is both the variance saved and the bias
risked. In words: invariance pays only if the orbit explains less than about `1/n` of the noise variance.
Simulated `n MSE`, keep/delete: 6.26/4.56, 6.27/6.24, 6.27/13.04 at `H=0.5, 1, 2` times `sigma/sqrt(n)` (theory 6.25 against 4.56, 6.25, 13).
**Label.** Nonparametric version of a classical mean-squared-error criterion for restrictions in regression (Toro-Vizcarrondo and Wallace 1968); Rutsch et al. (arXiv 2506.12869) treat adjustment
sets in linear Gaussian models. This form NEW?. It is a first-order statement for regular low-dimensional nuisance models, not for networks.

## 5. Partial identification when only normalised data are available
- With `(Z,A,Y)` alone the problem is ordinary unmeasured confounding; use existing sensitivity models. KNOWN.
- With an extra unlinked file of `(X,A)`, sharp bounds follow by pairing, within each `(A,Z)`, quantiles of `Y` with quantiles of `alpha` in the same or opposite order.
  This equals the linear-programming optimum in 20 random laws. It is Fan, Sherman and Shum (Econometrica 2014) conditional on `Z`. KNOWN.
- `tau_Z +/- P sqrt(E Var(Y|A,Z))` is valid but not sharp (last example: [-0.80, 0.42] against the sharp [-0.56, 0.21]).

Not worth space in the paper: an analyst who can compute `P` has the raw data and can simply apply the repair.

## 6. A better leakage bound for the paper
By Theorem 1(2b), with `h=beta l`:

`|Delta| <= sqrt(1-R^2) * Q`, `Q^2 = E[Var(e(X)|Z)/{e_Z(1-e_Z)}^2] <= E[1/{e_Z(1-e_Z)}]`.

It is never worse than Prop. 4, and it needs **two** leaks: level hidden by normalisation, and treatment that depends on what was hidden. The present bound is about 2 even when treatment ignores level.

| Setting | Delta | product bound | bound in the paper |
|---|---|---|---|
| Simulator, gamma 0 | 0 | 0 | 2.08 |
| Simulator, gamma 0.5 | 0.474 | 0.475 | 2.07 |
| Simulator, gamma 1 | 0.832 | 0.843 | 2.06 |
| Simulator, gamma 1.5 | 1.067 | 1.096 | 2.04 |
| Simulator, gamma 3 | 1.383 | 1.481 | 2.02 |
| Shop sales windows, gamma 1 | 0.312 | 0.339 | 1.333 |
| X5 windows, gamma 1 | 0.068 | 0.082 | 0.640 |

Caveats. It is tight here because every policy in the paper is a monotone function of level; if treatment follows another hidden feature it is looser. It needs `e(X)`, known in these designs and
otherwise estimated. The real-data rows use fitted `R^2` and `e_Z` (boosted trees, cross-fitted, 30,000 windows) and the known policy. They are level imbalances, not effect biases.

**Safe to estimate:** for *any* functions `k(A,Z)`, `r(A,Z)`, `|tau_Z-tau| <= sqrt(E(mu_A-k)^2) sqrt(E(alpha-r)^2)`, because residuals from the best predictor are the smallest and
the bias is the inner product of those residuals. Poor fits only widen it (0 violations in 500 deliberately wrong fits). It still needs `e(X)`.

## 7. Flaws in `paper/main.tex`, most serious first
1. **Prop. 3(b) does not describe RevIN as normally trained.** It assumes squared loss on `(Y-m)/s`, as in `models.fit_outcome` and `retail.head`. The RevIN repository (Informer baseline) and PatchTST
   de-normalise the output and then apply `MSELoss`. The factor is then `E[s]^2/E[s^2] <= 1`: attenuation, not amplification. The algebra is correct for the stated loss. Fix: state the loss, give all three factors.
2. **"RevIN is safe when the outcome moves one-for-one with level" (Conclusion; similar sentence under fixed effects) is false.** The effect must also be proportional to `s`. Counterexample: `Y=m+s g(Z)+tau A+eps`,
   randomised treatment; the RevIN plug-in returns `1.284 tau` (or `0.779 tau` with the usual loss). The shop-sales study adds a constant 0.2, so it is outside Prop. 3. There `E[s]E[1/s]=1.113` predicts up to
   +0.023 at `gamma=0`; `results/retail_gru.csv` shows +0.017 (sd 0.007 over five seeds). The Chronos run (+0.013, sd 0.033) is too noisy to tell. AIPW does not have this problem under randomisation.
3. **"An estimate from a fitted model ... makes the bound conservative" is wrong for the bound as a whole.** It holds for `R^2`. But `1/{e(1-e)}` is convex, so an underfitted propensity *lowers* the second factor. Exact example:
   `Delta=1.906`, bound with the true `e_Z` 1.955, bound with a constant fitted `e_Z` 0.560. The algebra of Prop. 4 itself is correct. Using section 6 also requires care: only the `(k,r)` form is safe against misfit in `Z`.
4. **Prop. 3(b),(c) need scale independent of level, shape and treatment.** With `s=exp(0.7 l)` the AIPW bias is 1.917 where (c) gives 1.141, and the plug-in 1.363 where (b) gives 1.692. The assumption is stated, but the abstract and
   conclusion drop it. In contrast (a) needs no independence at all: the proof only uses `E[(Y-m)/s|A,X]=g+tau_0 A`. State (a) more generally.
5. **Prop. 5 is correct but easy to misread.** Bias grows with `K`, but so does the effect, and relative bias *falls*: 1.19, 0.95, 0.87, 0.68, 0.59 at `K=1, 3, 4, 8, 12`. If level is bounded, `Delta_K` is bounded and relative bias
   tends to 0 when `tau+beta delta` is not 0. Add the assumptions `0<pi<1`, `E|L_1|<inf`, `L_1` not constant.
6. **Corollary.** "If both see only Z, neither is [correct]" is not true in general: with `beta=0` the RevIN outcome model is correct, and with `Delta=0` through `A _||_ l | Z` the propensity is. The final condition `beta Delta != 0` rescues the claim; reword.
7. **The bound covers level only**, although normalisation also deletes scale. `P` or `Q` with the full `e(X)` covers both.
8. **Wording.** "Closed-form bias": `Delta` is an integral found by quadrature. Limitations still says "one decision per unit, not treatment sequences", which contradicts Prop. 5.

Checked and found correct: Prop. 1 (both directions; add overlap and integrability), Prop. 2, the algebra of Prop. 3(a)-(c), Prop. 4 with true nuisances, the monotonicity argument in Prop. 5, both repairs.

## 8. Literature
Records opened: Chernozhukov et al. 2112.13398 (text read); Schulte et al. 2506.14329 (excerpts read); Akbar et al. 2610.09230 (text searched).
Abstract page or listing only: Christgau et al. 2402.12980; Melnychuk et al. 2311.11321; D'Amour and Franks 2104.05762; Rutsch et al. 2506.12869; Johansson et al. 1903.03448 (information lost by domain-invariant representations);
Wang et al. 2303.04745 (error from a wrong symmetry in prediction); Akbar et al. 2510.25128; Pfeuffer et al. 2608.25930. Bibliographic record or abstract only: Rosenbaum and Rubin 1983; Hansen 2008; Hahn 1998;
Fan, Sherman and Shum 2014; Toro-Vizcarrondo and Wallace 1968; Arnold et al. 2020 (compositional data and totals).

- **Must cite if this section is used:** Akbar et al., "Symmetry-Informed Causal Partial Identification" (October 2026), and their NeurIPS 2025 paper. They *assume* the outcome function is invariant and use the symmetry to reduce confounding.
  We study a symmetry *imposed* on covariates when it does not hold. Theorem 1(4) is the opposite case of their augmentation result.
- No paper found that states Theorem 1(3)-(4) or Theorem 2. The search was limited (about 12 queries: web, Lacuna, Wiley), so "we found no earlier statement" is the strongest wording allowed.

## 9. Verdict
The general theorem is correct and gives the paper a wider scope (rotation, augmentation, library size), but a careful reviewer will call its core a corollary of omitted-variable bias. **By itself it is framing, not a breakthrough.**
Worth adding: Theorem 2 with the loss-scale result, because it corrects the paper and gives a one-line change (weight the normalised loss by `s`); the product bound, because it turns a loose diagnostic into a nearly exact one;
and Theorem 1 in half a page, with (1), (2a) credited. Leave out sections 4 and 5, or give section 4 one sentence. The wider claim would carry weight only with an experiment outside time series, such as random-rotation or brightness augmentation, or library-size
normalisation, where the orbit position drives treatment. That experiment has not been done.
