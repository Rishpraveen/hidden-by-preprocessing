"""Numerical checks for REPORT.md. No neural networks: exact enumeration, quadrature, linear programs, simulation.

.venv/bin/python explore/theory_general/check.py        (about a minute, at most 2 threads)
"""
import itertools
import os
import sys
import warnings

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "2"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.dont_write_bytecode = True

import numpy as np
from scipy.optimize import linprog

from normcausal import sequence as q
from normcausal.sims import SCALE_BASE, SCALE_LOGSD, controlled, shape_policy, sigmoid

rng = np.random.default_rng(0)
close = lambda a, b, t=1e-10: np.testing.assert_allclose(a, b, atol=t, rtol=0)


def head(t):
    print(f"\n== {t}")


# ---------- exact laws on finitely many x: p(x), label z(x), policy e(x), arm means m1(x), m0(x) ----------
def cond(p, z, v):
    """E[v | Z] as a function of x."""
    return (np.bincount(z, p * v) / np.maximum(np.bincount(z, p), 1e-300))[z]


def adjusted(p, z, e, m1, m0):
    ez = cond(p, z, e)
    return (p * (cond(p, z, e * m1) / ez - cond(p, z, (1 - e) * m0) / (1 - ez))).sum()


def price(p, z, e):
    """(P, Q, W): worst-case bias constants of adjusting for z when the policy is e(x)."""
    ez = cond(p, z, e)
    P2 = (p / (e * (1 - e))).sum() - (p / (ez * (1 - ez))).sum()
    Q2 = (p * (e - ez) ** 2 / (ez * (1 - ez)) ** 2).sum()
    W = (p * abs(e - ez) / (2 * ez * (1 - ez))).sum()
    return np.sqrt(max(P2, 0)), np.sqrt(Q2), W


def images():
    """All 3-level 2x2 images; group C4 of rotations. Orbits of size 1, 2 and 4, so the action is not free."""
    X = np.array(list(itertools.product(range(3), repeat=4)))
    idx = {tuple(x): i for i, x in enumerate(X)}
    rot = lambda x: (x[2], x[0], x[3], x[1])
    R = np.empty((4, len(X)), int)
    for i, x in enumerate(X):
        y = tuple(x)
        for g in range(4):
            R[g, i] = idx[y]
            y = rot(y)
    _, z = np.unique(R.min(0), return_inverse=True)
    return X, R, z


def rand_law(n, lo=0.05):
    return rng.dirichlet(np.ones(n)), rng.uniform(lo, 1 - lo, n), rng.normal(size=n), rng.normal(size=n)


# 1 ------------------------------------------------------------------------------------------------------------
head("1. Images and rotations (exact, 81 images, 24 orbits): identity, sharp worst cases, augmentation, one scalar")
X, R, z = images()
print("orbits", z.max() + 1, "sizes", np.unique(np.bincount(z)))
for _ in range(200):
    p, e, m1, m0 = rand_law(len(X))
    ez, tau = cond(p, z, e), (p * (m1 - m0)).sum()
    bias = adjusted(p, z, e, m1, m0) - tau
    # (1) covariance identity
    close(bias, (p * (e - ez) * (m1 / ez + m0 / (1 - ez))).sum())
    P, Q, W = price(p, z, e)
    # (2a) worst case over outcomes with residual norm 1, and that it is attained
    h1, h0 = m1 - cond(p, z, e * m1) / ez, m0 - cond(p, z, (1 - e) * m0) / (1 - ez)
    H = np.sqrt((p * (e * h1 ** 2 + (1 - e) * h0 ** 2)).sum())
    assert abs(bias) <= P * H + 1e-12
    w1, w0 = 1 / ez - 1 / e, -(1 / (1 - ez) - 1 / (1 - e))
    close(np.sqrt((p * (e * w1 ** 2 + (1 - e) * w0 ** 2)).sum()), P, 1e-9)
    close(adjusted(p, z, e, w1 / P, w0 / P) - (p * (w1 - w0)).sum() / P, P, 1e-9)
    # (2b) outcomes with a common baseline h(x) in both arms
    k = (e - ez) / (ez * (1 - ez))
    close(np.sqrt((p * k ** 2).sum()), Q)
    close(adjusted(p, z, e, k / Q, k / Q), Q)
    assert Q <= np.sqrt((p / (ez * (1 - ez))).sum())            # never worse than the bound in the paper
    # (2c) outcomes in [0, 1]
    up = (e > ez).astype(float)
    close(adjusted(p, z, e, up, up) - 0, W)
    u1, u0 = rng.random(len(X)), rng.random(len(X))
    assert abs(adjusted(p, z, e, u1, u0) - (p * (u1 - u0)).sum()) <= W + 1e-12
    # (3) any other invariant feature is a coarsening of z: P cannot fall
    c = rng.integers(0, 6, z.max() + 1)[z]
    assert price(p, c, e)[0] >= P - 1e-12
    # (4) random rotations of the input, labels kept, squared loss: same limit as adjusting for z
    f = []
    for w, m in ((p * e, m1), (p * (1 - e), m0)):
        num, den = np.zeros(len(X)), np.zeros(len(X))
        for g in range(4):
            np.add.at(num, R[g], w * m / 4)
            np.add.at(den, R[g], w / 4)
        f.append(num / den)
    close((p * (f[0] - f[1])).sum() - tau, bias)
    # (5) one scalar repairs it: z plus the policy value (here rounded so that ties occur)
    e2 = np.round(e, 1).clip(.1, .9)
    _, s = np.unique(np.c_[z, np.round(10 * e2)], axis=0, return_inverse=True)
    close(adjusted(p, s.ravel(), e2, m1, m0), tau)
print("identity, P, Q, W attained; coarser invariant features never lower P; augmentation = invariance; scalar repair: ok")

wins = 0
for _ in range(2000):
    p, e, m1, m0 = rand_law(len(X))
    c = rng.integers(0, 6, z.max() + 1)[z]
    t = (p * (m1 - m0)).sum()
    wins += abs(adjusted(p, c, e, m1, m0) - t) < abs(adjusted(p, z, e, m1, m0) - t)
print(f"COUNTEREXAMPLE to 'the maximal invariant always has the least bias': coarser feature closer in {wins / 20:.0f}% of random laws")
assert wins > 0

# 2 ------------------------------------------------------------------------------------------------------------
head("2. Library size (exact): counts x = u * z, scale group; equivariance of the outcome")
u = np.tile([1., 2., 5.], 4)
zz = np.repeat(np.arange(4), 3)
n = len(u)


def plug(p, z, e, m1, m0, b, w):
    """Equivariant estimator: regress Y/b on (A, Z) with weights w(x), multiply back by b."""
    f1 = cond(p, z, w * e * m1 / b) / cond(p, z, w * e)
    f0 = cond(p, z, w * (1 - e) * m0 / b) / cond(p, z, w * (1 - e))
    return (p * b * (f1 - f0)).sum(), b * f1, b * f0


def aipw(p, z, e, m1, m0, h1, h0):
    ez = cond(p, z, e)
    return (p * (h1 - h0 + e / ez * (m1 - h1) - (1 - e) / (1 - ez) * (m0 - h0))).sum()


for _ in range(200):
    p, e, _, _ = rand_law(n)
    g1, g0 = rng.normal(size=(2, 4))
    m1, m0 = u * g1[zz], u * g0[zz]                               # equivariant outcome, arbitrary policy
    t = (p * (m1 - m0)).sum()
    for w in (np.ones(n), u ** 2):
        est, h1, h0 = plug(p, zz, e, m1, m0, u, w)
        close(est, t)
        close(aipw(p, zz, e, m1, m0, h1, h0), t)
    m1, m0 = rng.normal(size=(2, n))                              # arbitrary outcome, invariant policy
    ei = rng.uniform(.1, .9, 4)[zz]
    est, h1, h0 = plug(p, zz, ei, m1, m0, u, np.ones(n))
    t = (p * (m1 - m0)).sum()
    close(aipw(p, zz, ei, m1, m0, h1, h0), t)                     # AIPW safe
    close(plug(p, zz, ei, m1, m0, u, u)[0], t)                    # weights b(x): plug-in safe as well
    d = (m1 - m0) / u
    close(est - t, -(p * (u - cond(p, zz, u)) * (d - cond(p, zz, d))).sum())   # plug-in is not
print("equivariant outcome: safe for every policy; invariant policy: AIPW safe, equivariant plug-in biased by -E Cov(b, d1-d0 | Z), unless loss is weighted by b")

# 3 ------------------------------------------------------------------------------------------------------------
head("3. RevIN: loss scale, additive effects, and scale that is not independent")
J, S = np.exp(SCALE_LOGSD ** 2), np.exp(-SCALE_LOGSD ** 2)
N = 1_000_000
lev, s, zl = rng.normal(size=N), SCALE_BASE * np.exp(SCALE_LOGSD * rng.normal(size=N)), rng.normal(size=N)
bins = np.digitize(zl, np.quantile(zl, np.linspace(0, 1, 61)[1:-1]))


def revin(a, r, w):
    """Mean over units of s * (f1 - f0), f = weighted cell means of the normalised outcome r = (y - m)/s."""
    f = [np.bincount(bins[a == k], (w * r)[a == k]) / np.bincount(bins[a == k], w[a == k]) for k in (1, 0)]
    return (s * (f[0] - f[1])[bins]).mean()


g, c = 1.0, 5.0
a = (rng.random(N) < sigmoid(g * lev + 0.5 * zl)).astype(int)
nodes, wq = np.polynomial.hermite_e.hermegauss(80)
wq = wq / wq.sum()
pp = sigmoid(g * nodes[None] + 0.5 * nodes[:, None])
D = (wq * ((pp * nodes * wq).sum(1) / (pp * wq).sum(1) - ((1 - pp) * nodes * wq).sum(1) / ((1 - pp) * wq).sum(1))).sum()
r = 1.0 * a + c * lev / s + 0.5 * rng.normal(size=N)              # (y - m)/s with effect proportional to s
for name, w, fac in (("loss on normalised scale", np.ones(N), J), ("normalised loss weighted by s", s, 1.0),
                     ("loss on original scale (standard RevIN)", s ** 2, S)):
    b = revin(a, r, w) - s.mean()
    print(f"  level bias, {name}: simulated {b:.3f}, theory c*Delta*{fac:.3f} = {c * D * fac:.3f}")
    assert abs(b - c * D * fac) < 0.06
a = (rng.random(N) < 0.5).astype(int)                              # randomised trial, no confounding at all
r = 1.0 * a / s + 0.1 * rng.normal(size=N)                        # additive effect of 1 in original units
for name, w, fac in (("normalised", np.ones(N), J), ("s-weighted", s, 1.0), ("original", s ** 2, S)):
    b = revin(a, r, w)
    print(f"  RCT, true additive effect 1, {name} loss: RevIN plug-in {b:.3f}, theory {fac:.3f}")
    assert abs(b - fac) < 0.02
# scale moves with level and treatment: exact two-point law, Z trivial, m = level, Y = m + s*tau0*A + c*level
for kap in (0.0, 0.7, -0.7):
    l = np.array([-1., 1.])
    ss, p, e, zt = np.exp(kap * l), np.array([.7, .3]), sigmoid(1.5 * l), np.zeros(2, int)
    m1, m0 = l + ss + l, l + l
    f1, f0 = (p * e * (m1 - l) / ss).sum() / (p * e).sum(), (p * (1 - e) * (m0 - l) / ss).sum() / (p * (1 - e)).sum()
    est = (p * ss * (f1 - f0)).sum()
    dr = aipw(p, zt, e, m1, m0, l + ss * f1, l + ss * f0)
    t = (p * (m1 - m0)).sum()
    dl = (p * e * l).sum() / (p * e).sum() - (p * (1 - e) * l).sum() / (p * (1 - e)).sum()
    print(f"  s = exp({kap:+.1f}*level): plug-in bias {est - t:.3f} (Prop. 3b says {dl * (p * ss).sum() * (p / ss).sum():.3f}), "
          f"AIPW bias {dr - t:.3f} (Prop. 3c says {dl:.3f})")

# 4 ------------------------------------------------------------------------------------------------------------
head("4. Leakage bound: old against product form, controlled simulator (R2 = 0)")
zlast = controlled(20000, 0, 0, seed=123).x[:, :, 0]
zlast = (zlast[:, -1] - zlast.mean(1)) / zlast.std(1)
off = shape_policy(zlast)[:, None]
print("  gamma  Delta   old bound   |beta|*Q   P-form")
for g in (0.0, 0.25, 0.5, 1.0, 1.5, 3.0):
    p = sigmoid(g * nodes[None] + off)
    ez = (p * wq).sum(1)
    l1, l0 = (p * nodes * wq).sum(1) / ez, ((1 - p) * nodes * wq).sum(1) / (1 - ez)
    D = (l1 - l0).mean()
    old = np.sqrt((1 / (ez * (1 - ez))).mean())
    Q = np.sqrt((((p - ez[:, None]) ** 2 * wq).sum(1) / (ez * (1 - ez)) ** 2).mean())
    v1, v0 = (p * nodes ** 2 * wq).sum(1) / ez - l1 ** 2, ((1 - p) * nodes ** 2 * wq).sum(1) / (1 - ez) - l0 ** 2
    P = np.sqrt((wq * (2 + 2 * np.cosh(g * nodes[None] + off))).sum(1).mean() - (1 / (ez * (1 - ez))).mean())
    Pf = P * np.sqrt((ez * v1 + (1 - ez) * v0).mean())
    print(f"  {g:4.2f}  {D:6.3f}  {old:8.3f}  {Q:9.3f}  {Pf:8.3f}")
    assert D <= Q + 1e-9 <= old + 1e-9 and D <= Pf + 1e-9

print("  'Conservative when estimated' fails for the overlap factor. Exact example, Z in {0,1}, U binary, level = U:")
eps, eta = 0.02, 0.001
pu = np.array([1 - eps, eps, eps, 1 - eps]) / 2                   # cells (z,u) = 00, 01, 10, 11
zc, U = np.array([0, 0, 1, 1]), np.array([0., 1., 0., 1.])
e = np.where(U == 1, 1 - eta, eta)
sd = np.sqrt((pu * (U - .5) ** 2).sum())
l = (U - .5) / sd
D = adjusted(pu, zc, e, l, l)
V = (pu * (l - cond(pu, zc, l)) ** 2).sum()
ez, ebar = cond(pu, zc, e), (pu * e).sum()
true_b, est_b = np.sqrt(V * (pu / (ez * (1 - ez))).sum()), np.sqrt(V / (ebar * (1 - ebar)))
print(f"  Delta {D:.3f}, bound with true e(Z) {true_b:.3f}, bound with an underfitted (constant) e(Z) {est_b:.3f}")
assert est_b < D <= true_b
# Repaired version: product of two residual norms with ANY fitted functions of (A, Z)
bad = 0
X, R, z = images()
for _ in range(500):
    p, e, m1, m0 = rand_law(len(X))
    b = adjusted(p, z, e, m1, m0) - (p * (m1 - m0)).sum()
    k1, k0, a1, a0 = rng.normal(size=(4, z.max() + 1))[:, z] * rng.choice([0, .3, 3])
    H = np.sqrt((p * (e * (m1 - k1) ** 2 + (1 - e) * (m0 - k0) ** 2)).sum())
    A = np.sqrt((p * (e * (1 / e - a1) ** 2 + (1 - e) * (-1 / (1 - e) - a0) ** 2)).sum())
    bad += abs(b) > H * A + 1e-12
print("  product bound with arbitrary (wrong) fitted functions of (A,Z): violations", bad, "of 500")
assert bad == 0

# 5 ------------------------------------------------------------------------------------------------------------
head("5. When does dropping the orbit coordinate pay? U binary, e = .8/.2, noise sd 1, n = 4000")
n, reps, eu = 4000, 200_000, np.array([.8, .2])
Ea, Eaz = (1 / (eu * (1 - eu))).mean(), 4.0
P = np.sqrt(Ea - Eaz)
w = np.array([[1 / .8 - 2, 1 / .2 - 2], [-(1 / .2 - 2), -(1 / .8 - 2)]])   # alpha - alpha_Z, rows A = 1, 0; columns U
for eta in (0.5, 1.0, 2.0):
    h = eta / np.sqrt(n) * w / P
    nu = rng.binomial(n, .5, reps); nu = np.c_[nu, n - nu]
    n1 = rng.binomial(nu, eu); n0 = nu - n1
    y1, y0 = h[0] + rng.normal(size=(reps, 2)) / np.sqrt(n1), h[1] + rng.normal(size=(reps, 2)) / np.sqrt(n0)
    tau = (h[0] - h[1]).mean()
    full = (nu / n * (y1 - y0)).sum(1) - tau
    drop = (n1 * y1).sum(1) / n1.sum(1) - (n0 * y0).sum(1) / n0.sum(1) - tau
    a, b = n * (full ** 2).mean(), n * (drop ** 2).mean()
    print(f"  ||h|| = {eta} sigma/sqrt(n): n*MSE keep {a:.3f} (theory {Ea:.3f}), drop {b:.3f} (theory {Eaz + eta ** 2 * P ** 2:.3f})")
    assert abs(a / Ea - 1) < .03 and abs(b / (Eaz + eta ** 2 * P ** 2) - 1) < .03

# 6 ------------------------------------------------------------------------------------------------------------
head("6. Only normalised (Z,A,Y) plus an unlinked file of (X,A): sharp interval, linear program against rearrangement")
for _ in range(20):
    nu_, ny = 4, 5
    pz, y = rng.dirichlet(np.ones(2)), np.sort(rng.normal(size=ny))
    lo_hi, lp, tz, P2, V = [0., 0.], [0., 0.], 0., 0., 0.
    for k in range(2):
        pu, e = rng.dirichlet(np.ones(nu_)), rng.uniform(.1, .9, nu_)
        ez = (pu * e).sum()
        P2 += pz[k] * ((pu / (e * (1 - e))).sum() - 1 / (ez * (1 - ez)))
        for sgn, pr, wt, tot in ((1, pu * e / ez, 1 / e, ez), (-1, pu * (1 - e) / (1 - ez), 1 / (1 - e), 1 - ez)):
            py = rng.dirichlet(np.ones(ny))
            tz += sgn * pz[k] * (py * y).sum()
            V += pz[k] * tot * ((py * y ** 2).sum() - (py * y).sum() ** 2)
            C = pz[k] * tot * sgn * np.outer(y, wt)
            Aeq = np.r_[np.kron(np.eye(ny), np.ones(nu_)), np.kron(np.ones(ny), np.eye(nu_))]
            for j, d in enumerate((1, -1)):
                lp[j] += d * linprog(d * C.ravel(), A_eq=Aeq, b_eq=np.r_[py, pr]).fun
            v = []
            for o in (np.argsort(wt), np.argsort(-wt)):             # comonotone, antitone coupling with sorted y
                cuts = np.unique(np.r_[0, np.cumsum(py), np.cumsum(pr[o])].clip(0, 1))
                mid, dt = (cuts[1:] + cuts[:-1]) / 2, np.diff(cuts)
                at = lambda val, pp, t: val[np.searchsorted(np.cumsum(pp), t).clip(0, len(val) - 1)]
                v.append(pz[k] * tot * sgn * (dt * at(y, py, mid) * at(wt[o], pr[o], mid)).sum())
            lo_hi[0] += min(v); lo_hi[1] += max(v)
    close(lo_hi, lp, 1e-7)
    r = np.sqrt(P2 * V)
    assert tz - r <= lp[0] + 1e-9 and lp[1] <= tz + r + 1e-9
print(f"  rearrangement = linear program in 20 random laws; last: naive {tz:.3f}, sharp [{lp[0]:.3f}, {lp[1]:.3f}], "
      f"Cauchy-Schwarz [{tz - r:.3f}, {tz + r:.3f}] (valid, not sharp)")

# 7 ------------------------------------------------------------------------------------------------------------
head("7. K-decision proposition: absolute against relative bias (settings of normcausal/sequence.py)")
prev = 0
for K in (1, 2, 3, 4, 6, 8, 12):
    d, t = q.predicted(K, 1.0, n=4000), K * (1 + q.BETA * q.FEEDBACK)
    print(f"  K={K:2d}  bias {d:.3f}  true effect {t:.2f}  relative {d / t:.3f}")
    assert d > prev
    prev = d

# 8 ------------------------------------------------------------------------------------------------------------
head("8. The paper's real windows with its known policies: level imbalance Delta, product bound Q, bound in the paper")
if os.path.exists("data/retail_windows.npz") and os.path.exists("data/x5/weekly.npz"):
    from sklearn.ensemble import HistGradientBoostingRegressor
    r, x5 = np.load("data/retail_windows.npz"), np.load("data/x5/weekly.npz")
    for name, X, grp, shape in (("shop sales", r["X"], r["P"], .3), ("X5", x5["X"], np.arange(len(x5["X"])), .3)):
        i = np.sort(np.random.default_rng(0).permutation(len(X))[:30000])
        X, grp = X[i].astype(float), grp[i]
        m, s = X.mean(1), X.std(1) + 1e-6 * (abs(X.mean(1)) + 1e-6)
        Z, l = (X - m[:, None]) / s[:, None], (m - m.mean()) / m.std()
        e = sigmoid(l + shape * Z[:, -1])
        half = np.random.default_rng(1).random(grp.max() + 1)[grp] < .5
        lh, eh = np.zeros(len(X)), np.zeros(len(X))
        for tr in (half, ~half):
            for t, out in ((l, lh), (e, eh)):
                out[~tr] = HistGradientBoostingRegressor(max_iter=200, random_state=0).fit(Z[tr], t[tr]).predict(Z[~tr])
        eh, V = eh.clip(.02, .98), ((l - lh) ** 2).mean()
        w = 1 / (eh * (1 - eh))
        D, Q = ((l - lh) * (e - eh) * w).mean(), np.sqrt(((e - eh) ** 2 * w ** 2).mean())
        print(f"  {name}: 1-R2 {V:.3f}, Delta {D:.3f}, product bound {np.sqrt(V) * Q:.3f}, bound in the paper {np.sqrt(V * w.mean()):.3f}")
        assert D <= np.sqrt(V) * Q <= np.sqrt(V * w.mean()) * 1.02
else:
    print("  data not present, skipped")
print("\nall checks passed")
