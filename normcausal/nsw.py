"""NSW job training: real treatment, real outcome, randomised benchmark.

Trained men from the experiment (Dehejia-Wahba sample) against survey controls (CPS or PSID).
Their two pre-treatment earnings years play the role of the history window.
Design fixed before looking at any estimate:
 - estimand ATT, AIPW, 5-fold cross-fitting, linear and boosted learners, both reported;
 - one trimmed sample shared by all arms, from a propensity using ALL covariates, kept in [0.1, 0.9];
 - the experimental benchmark is recomputed with the same trimming rule;
 - RevIN is not run: most trainees have identical (zero) earnings in both years, so s = 0.
"""
import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

COLS = ["a", "age", "educ", "black", "hisp", "married", "nodeg", "re74", "re75", "re78"]
DEMO = ["age", "educ", "black", "hisp", "married", "nodeg"]


def read(name):
    return pd.read_csv(f"data/nsw/{name}.txt", sep=r"\s+", header=None, names=COLS)


def features(d, arm):
    w = d[["re74", "re75"]].to_numpy() / 1000
    m, s = w.mean(1, keepdims=True), w.std(1, keepdims=True)
    z = np.divide(w - m, s, out=np.zeros_like(w), where=s > 0)
    demo = np.c_[d[DEMO].to_numpy(), d.age ** 2]
    if arm == "none":
        return demo
    if arm == "raw":
        return np.c_[demo, w, w == 0]
    if arm == "instance":
        return np.c_[demo, z]
    if arm == "instance+stats":
        return np.c_[demo, z, m, s, m == 0]
    raise ValueError(arm)


def learners(kind):
    if kind == "linear":
        return (make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
                make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 3, 12))))
    p = dict(max_iter=100, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=20, random_state=0)
    return HistGradientBoostingClassifier(**p), HistGradientBoostingRegressor(**p)


def crossfit(X, a, y, kind, seed=0):
    e, mu0 = np.zeros(len(a)), np.zeros(len(a))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, a):
        c, r = learners(kind)
        e[te] = c.fit(X[tr], a[tr]).predict_proba(X[te])[:, 1]
        q = tr[a[tr] == 0]
        mu0[te] = r.fit(X[q], y[q]).predict(X[te])
    return e, mu0


def att(d, arm, kind, seed=0):
    a, y = d.a.to_numpy().astype(int), d.re78.to_numpy()
    e, mu0 = crossfit(features(d, arm), a, y, kind, seed)
    e = np.clip(e, 0.01, 0.99)
    w = e / (1 - e) * (a == 0)
    return (y - mu0)[a == 1].mean() - (w * (y - mu0)).sum() / w.sum()


def trimmed(source):
    """Trim once on the full covariate set. Also returns the benchmark under the same rule."""
    t, rc, c = read("nswre74_treated"), read("nswre74_control"), read(source)
    d = pd.concat([t, c.assign(a=0)], ignore_index=True)
    X, a = features(d, "raw"), d.a.to_numpy().astype(int)
    e, _ = crossfit(X, a, d.re78.to_numpy(), "linear")
    full = learners("linear")[0].fit(X, a)
    ec = full.predict_proba(features(rc, "raw"))[:, 1]
    k, kc = (e > .1) & (e < .9), (ec > .1) & (ec < .9)
    return d[k].reset_index(drop=True), rc[kc].re78.to_numpy()


ARMS = ("none", "instance", "raw", "instance+stats")


def boot(args):
    source, b = args
    warnings.filterwarnings("ignore")
    d, rc = trimmed(source)
    if b:                                            # b = 0 is the point estimate
        rng = np.random.default_rng(b)
        idx = np.concatenate([rng.choice(np.flatnonzero(d.a == k), (d.a == k).sum()) for k in (0, 1)])
        d, rc = d.iloc[idx].reset_index(drop=True), rng.choice(rc, len(rc))
    y1 = d.re78[d.a == 1].mean()
    out = dict(source=source, b=b, n1=int(d.a.sum()), n0=int((d.a == 0).sum()), nrc=len(rc),
               benchmark=y1 - rc.mean(), naive=y1 - d.re78[d.a == 0].mean())
    for kind in ("linear", "boosted"):
        for arm in ARMS:
            # Average over fold splits for the point estimate only.
            out[f"{kind}|{arm}"] = np.mean([att(d, arm, kind, s) for s in range(20 if b == 0 else 1)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--workers", type=int, default=5)
    o = ap.parse_args()
    with ProcessPoolExecutor(o.workers) as ex:
        r = pd.DataFrame(ex.map(boot, [(s, b) for s in ("cps_controls", "psid_controls") for b in range(o.boot + 1)], chunksize=4))
    r.to_csv("results/nsw_boot.csv", index=False)
    rows = []
    for s, g in r.groupby("source"):
        p, q = g[g.b == 0].iloc[0], g[g.b > 0]
        for c in ["naive"] + [f"{k}|{a}" for k in ("linear", "boosted") for a in ARMS]:
            diff = q[c] - q.benchmark
            rows.append(dict(source=s, n1=p.n1, n0=p.n0, method=c, estimate=p[c], benchmark=p.benchmark,
                             error=p[c] - p.benchmark, lo=diff.quantile(.025), hi=diff.quantile(.975)))
        for k in ("linear", "boosted"):
            dd = q[f"{k}|instance"] - q[f"{k}|instance+stats"]
            rows.append(dict(source=s, method=f"{k}: instance minus instance+stats",
                             estimate=p[f"{k}|instance"] - p[f"{k}|instance+stats"], lo=dd.quantile(.025), hi=dd.quantile(.975)))
    t = pd.DataFrame(rows).round(0)
    t.to_csv("results/table_nsw.csv", index=False)
    print(t.to_string())


if __name__ == "__main__":
    main()
