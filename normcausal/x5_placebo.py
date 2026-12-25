"""Does the placebo check predict the bias of pretrained models on X5?

DESIGN, fixed on 25 December 2026 after the X5 bias of six models and two reference windows had been seen (chronos-bolt-tiny, mantis-8m,
toto-2.0-4m, chronos-3-tiny, moirai-2.0-small, lag-llama, raw and z-scored window) and before that of any other model. No placebo value had been computed.
- Same samples, folds, 16 components, heads and seeds as normcausal.x5 at gamma 1; representation only, without window statistics.
- Placebo: AIPW with the standardised pre-treatment level as the outcome. The true effect on it is zero.
- Predicted bias (primary) = placebo * slope of purchase on level given treatment and the representation, from residuals, as in normcausal.placebo.
- Purchase is binary and need not be linear in level, so a second version replaces level by the purchase rate expected from (mean, log SD) alone,
  fitted on the other fold. It needs outcomes; its predicted bias is the placebo itself.
- Judged on models whose bias had not been seen: correlation and mean absolute error across models, for both versions. All models are reported.

python -m normcausal.x5_placebo NAME EMBEDDING.npy [--seeds 10 --workers 5]
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "1")

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

from .models import aipw, window_stats
from .placebo import slope
from .retail import compress, head
from .sims import sigmoid
from .x5 import W, policy, reject

OUT = "results/x5_placebo.csv"


def one(cfg):
    torch.set_num_threads(1)
    name, path, seed, n, epochs = cfg
    z = np.load(W)
    X, a, y = z["X"], z["a"].astype(int), z["y"].astype(float)
    truth = y[a == 1].mean() - y[a == 0].mean()
    level = X.mean(1)
    level = (level - level.mean()) / level.std()
    rng = np.random.default_rng(seed)
    p = policy(X, 1.0)
    keep = rng.permutation(np.flatnonzero(reject(a, p, rng)))[:n]            # identical draws to normcausal.x5.one
    X, a, y, level, n = X[keep], a[keep], y[keep], level[keep], len(keep)
    m, s = window_stats(X[:, :, None])
    st = np.stack([m, np.log(s)], 1)
    E = np.load(path, mmap_mode="r")[keep]
    folds = np.array_split(rng.permutation(n), 2)
    score, e = np.zeros(n), np.zeros(n)
    for te, tr in (folds, folds[::-1]):
        score[te] = HistGradientBoostingRegressor(max_iter=100, learning_rate=0.05, random_state=seed).fit(st[tr][a[tr] == 0], y[tr][a[tr] == 0]).predict(st[te])
    target = {"y": y, "level": level, "score": score}
    mu = {k: np.zeros((n, 2)) for k in target}
    for te, tr in (folds, folds[::-1]):
        F = compress(E, tr)
        for k, v in target.items():
            c, r = v[tr].mean(), v[tr].std()
            mu[k][te] = head(F[tr], (v[tr] - c) / r, a[tr], 2, seed, epochs)(F[te]) * r + c
        e[te] = sigmoid(head(F[tr], a[tr].astype(float), None, 1, seed, epochs)(F[te])[:, 0])
    est = {k: aipw(v, a, mu[k], e).mean() for k, v in target.items()}
    b = slope(y, level, a, mu)
    return dict(model=name, seed=seed, n=n, bias=est["y"] - truth, placebo_level=est["level"], slope=b, predicted=est["level"] * b, predicted_score=est["score"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("path")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=5)
    o = ap.parse_args()
    with ProcessPoolExecutor(o.workers) as ex:
        d = pd.DataFrame(ex.map(one, [(o.name, o.path, s, 80000, 20) for s in range(o.seeds)]))
    if os.path.exists(OUT):
        old = pd.read_csv(OUT)
        d = pd.concat([old[old.model != o.name], d])
    d.to_csv(OUT, index=False)
    g = d[d.model == o.name][["bias", "predicted", "predicted_score"]].mean() * 100
    print(o.name, g.round(2).to_dict(), flush=True)


if __name__ == "__main__":
    main()
