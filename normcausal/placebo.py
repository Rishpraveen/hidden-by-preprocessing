"""Placebo check for preprocessing: run the usual estimator with the pre-treatment level as the outcome.

Treatment cannot change the past, so the true effect on the level is zero. Whatever the estimator reports is
confounding by level that the input representation hides. It needs no outcome data. For an outcome that is additive in the
standardised level with slope beta, bias = beta * placebo (Proposition 2).
Here placebo * slope is compared with the measured bias; slope = cross-fitted coefficient of the outcome on level given
treatment and the input representation, estimated from the same factual data (no counterfactuals).
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "2")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .models import aipw, window_stats
from .retail import TAU as RETAIL_TAU
from .sims import controlled, sigmoid


def nuisances(F, a, targets, folds, seed):
    mu, e = {k: np.zeros((len(a), 2)) for k in targets}, np.zeros(len(a))
    for te, tr in (folds, folds[::-1]):
        e[te] = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, random_state=seed).fit(F[tr], a[tr]).predict_proba(F[te])[:, 1]
        for k, v in targets.items():
            for t in (0, 1):
                i = tr[a[tr] == t]
                mu[k][te, t] = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, random_state=seed).fit(F[i], v[i]).predict(F[te])
    return mu, e


def slope(y, l, a, mu):
    ry, rl = (v - mu[k][np.arange(len(a)), a] for k, v in (("y", y), ("level", l)))
    return (ry * rl).sum() / (rl ** 2).sum()


def one(cfg):
    study, gamma, seed = cfg
    rng = np.random.default_rng(seed)
    if study == "controlled":
        d = controlled(8000, gamma, 1.0, "exogenous", seed=6000 + seed)
        X, a, y, truth = d.x[:, :, 0], d.a, d.y, (d.y_cf[:, 1] - d.y_cf[:, 0]).mean()
        folds = np.array_split(rng.permutation(len(a)), 2)
    else:
        z = np.load("data/retail_windows.npz")
        i = rng.choice(len(z["X"]), 20000, replace=False)
        X, P = z["X"][i], z["P"][i]
        m, s = window_stats(X[:, :, None])
        a = (rng.random(len(i)) < sigmoid(gamma * (m - m.mean()) / m.std() + 0.3 * (X[:, -1] - m) / s)).astype(int)
        y, truth = z["Y"][i] + RETAIL_TAU * a, RETAIL_TAU
        half = rng.permutation(z["P"].max() + 1) % 2
        folds = [np.flatnonzero(half[P] == k) for k in (0, 1)]
    m, s = window_stats(X[:, :, None])
    level, Z = (m - m.mean()) / m.std(), (X - m[:, None]) / s[:, None]
    rows = []
    for arm, F in (("z-score", Z), ("z-score + statistics", np.column_stack([Z, m, np.log(s)]))):
        mu, e = nuisances(F, a, {"y": y, "level": level}, folds, seed)
        rows.append(dict(study=study, gamma=gamma, seed=seed, arm=arm, placebo=aipw(level, a, mu["level"], e).mean(), slope=slope(y, level, a, mu),
                         bias=aipw(y, a, mu["y"], e).mean() - truth))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=2)
    o = ap.parse_args()
    jobs = [(st, g, s) for st in ("controlled", "retail") for g in (0.0, 0.5, 1.0) for s in range(o.seeds)]
    with ProcessPoolExecutor(o.workers) as ex:
        r = pd.DataFrame(sum(ex.map(one, jobs), []))
    r["predicted"] = r.placebo * r.slope
    r.to_csv("results/placebo.csv", index=False)
    print(r.groupby(["study", "arm", "gamma"])[["placebo", "slope", "predicted", "bias"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
