"""X5 RetailHero trial: real treatment, real outcome, real histories, randomised benchmark.

Confounding is induced by RCT rejection sampling (Keith et al., TMLR 2023): keep unit i with
probability proportional to P*(a_i | history) / P(a_i). This preserves the covariate distribution
and the outcome law, so the full-trial effect remains the truth, while treatment now depends on level.
Nothing about treatments or outcomes is simulated; only which units are kept.
The outcome (did the client buy) is a separate variable, so RevIN has nothing to restore.
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "1")

import numpy as np
import pandas as pd
import torch

from .models import aipw, fit_outcome, fit_propensity, window_stats
from .retail import compress, head
from .sims import Data, sigmoid

W, EMB = "data/x5/weekly.npz", "data/x5/chronos.npy"


def policy(X, gamma):
    m, s = window_stats(X[:, :, None])
    return sigmoid(gamma * (m - m.mean()) / m.std() + 0.3 * (X[:, -1] - m) / s)


def reject(a, p, rng):
    """Boolean keep mask for a trial with P(A=1) = mean(a), targeting P*(A=1|C) = p."""
    pa, ps = np.where(a == 1, a.mean(), 1 - a.mean()), np.where(a == 1, p, 1 - p)
    bound = max((p / a.mean()).max(), ((1 - p) / (1 - a.mean())).max())
    return rng.random(len(a)) < ps / pa / bound


def embed():
    from chronos import BaseChronosPipeline
    torch.set_num_threads(4)
    X = np.load(W)["X"]
    pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-tiny", device_map="cpu")
    with torch.no_grad():
        E = [pipe.embed(torch.tensor(b, dtype=torch.float32))[0].flatten(1) for b in np.array_split(X, 200)]
    np.save(EMB, torch.cat(E).numpy())


def one(cfg):
    torch.set_num_threads(1)
    encoder, gamma, seed, n, epochs = cfg
    z = np.load(W)
    X, a, y = z["X"], z["a"].astype(int), z["y"].astype(float)
    truth = y[a == 1].mean() - y[a == 0].mean()
    rng = np.random.default_rng(seed)
    p = policy(X, gamma)
    keep = rng.permutation(np.flatnonzero(reject(a, p, rng)))[:n]
    X, a, y, p, n = X[keep], a[keep], y[keep], p[keep], len(keep)
    d = Data(X[:, :, None], a, y, None)
    m, s = window_stats(d.x)
    st = np.stack([m, np.log(s)], 1)
    E = np.load(EMB, mmap_mode="r")[keep] if encoder == "chronos" else None
    folds = np.array_split(rng.permutation(n), 2)
    arms = ("global", "instance", "instance+stats") if encoder == "gru" else ("instance", "instance+stats")
    mu, e = {k: np.zeros((n, 2)) for k in arms}, {k: np.zeros(n) for k in arms}
    for te, tr in (folds, folds[::-1]):
        pc = compress(E, tr) if E is not None else None
        for k in arms:
            if encoder == "gru":
                mu[k][te] = fit_outcome(k, "gru", d, tr, 2, seed, epochs)(d.x[te])
                e[k][te] = fit_propensity(k, "gru", d, tr, seed, epochs)(d.x[te])
            else:
                F = np.concatenate([pc, st], 1) if k == "instance+stats" else pc
                c, r = y[tr].mean(), y[tr].std()
                mu[k][te] = head(F[tr], (y[tr] - c) / r, a[tr], 2, seed, epochs)(F[te]) * r + c
                e[k][te] = sigmoid(head(F[tr], a[tr].astype(float), None, 1, seed, epochs)(F[te])[:, 0])
    rows = []
    def add(arm, est, v, se=np.nan):
        rows.append(dict(encoder=encoder, gamma=gamma, seed=seed, n=n, arm=arm, estimator=est, estimate=v,
                         truth=truth, bias=v - truth, se=se))
    add("no adjustment", "difference in means", y[a == 1].mean() - y[a == 0].mean())
    psi = {k: aipw(y, a, mu[k], e[k]) for k in arms}
    psi["instance + stats propensity"] = aipw(y, a, mu["instance"], e["instance+stats"])
    psi["true propensity (check)"] = aipw(y, a, mu["instance+stats"], p)
    for k in arms:
        add(k, "plug-in", (mu[k][:, 1] - mu[k][:, 0]).mean())
    for k, v in psi.items():
        add(k, "aipw", v.mean(), v.std() / np.sqrt(n))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="chronos")
    ap.add_argument("--n", type=int, default=40000)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--embed", action="store_true")
    o = ap.parse_args()
    if o.embed:
        return embed()
    jobs = [(o.encoder, g, s, o.n, o.epochs) for s in range(o.seeds) for g in (0.0, 0.5, 1.0)]
    t0 = time.time()
    with ProcessPoolExecutor(o.workers) as ex:
        r = pd.DataFrame(sum(ex.map(one, jobs), []))
    r.to_csv(f"results/x5_{o.encoder}.csv", index=False)
    print(f"{len(jobs)} jobs, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
