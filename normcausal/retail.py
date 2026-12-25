"""Semi-synthetic study on UCI Online Retail II.

Real: weekly log-sales histories AND the real next-week outcome, so whether level matters for
the outcome beyond what RevIN restores is decided by the data. Simulated: treatment assignment
(level-dependent, strength gamma) and a constant additive effect TAU, so the truth is known.
Seeds redraw assignment and folds; the dataset is fixed, so intervals do not cover resampling shops.

Settings fixed on held-out loss with seed 77, which the study does not use: the embedding is reduced
to 16 principal components in every arm (768 raw features drown the two statistics), 60 epochs.
gamma stops at 1.0: at 1.5 about 4.5% of propensities fall outside [0.05, 0.95].

Encoders: "gru" (trained) and "chronos" (frozen Chronos-Bolt embedding with trained heads).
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
from torch import nn

from .models import _train, aipw, fit_outcome, fit_propensity, window_stats
from .sims import Data, sigmoid

TAU, L = 0.2, 32
CACHE = "data/retail_windows.npz"


def build(stride=4, min_active=16):
    d = pd.read_parquet("data/retail.parquet").drop_duplicates()
    code = d.StockCode.str.upper().str.strip()
    d = d.assign(code=code)[(d.Quantity > 0) & (d.Price > 0) & ~d.Invoice.str.startswith("C")
                            & code.str.match(r"^\d{5}")]
    week = (d.InvoiceDate.dt.normalize() - pd.Timestamp("2009-11-30")).dt.days // 7
    last = week.max()                                   # last week is incomplete: drop it
    g = d.assign(week=week)[week < last].groupby(["code", "week"]).Quantity.sum().unstack(fill_value=0)
    g = g.reindex(columns=range(last), fill_value=0)
    v = np.log1p(g.to_numpy(float))
    X, Y, P = [], [], []
    for s in range(0, last - L, stride):
        w = v[:, s:s + L]
        ok = (w > 0).sum(1) >= min_active
        X.append(w[ok]); Y.append(v[ok, s + L]); P.append(np.flatnonzero(ok))
    X, Y, P = map(np.concatenate, (X, Y, P))
    np.savez(CACHE, X=X, Y=Y, P=P)
    return X, Y, P


def embed(X):
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-tiny", device_map="cpu")
    with torch.no_grad():
        E = [pipe.embed(torch.tensor(b, dtype=torch.float32))[0].flatten(1) for b in np.array_split(X, 1 + len(X) // 1000)]
    np.save("data/retail_chronos.npy", torch.cat(E).numpy())


def head(F, target, a, n_out, seed, epochs=60, weight=None):
    """MLP on fixed features. a=None fits a propensity model."""
    torch.manual_seed(seed)
    mu, sd = F.mean(0), F.std(0) + 1e-6
    f = lambda q: torch.tensor((q - mu) / sd, dtype=torch.float32)
    x, t = f(F), torch.tensor(target, dtype=torch.float32)
    net = nn.Sequential(nn.Linear(F.shape[1], 32), nn.ReLU(), nn.Dropout(0.1), nn.Linear(32, n_out))
    if a is None:
        bce = nn.BCEWithLogitsLoss()
        loss = lambda _, b: bce(net(x[b])[:, 0], t[b])
    else:
        a = torch.tensor(a)
        w = torch.ones(len(t)) if weight is None else torch.tensor(weight / weight.mean(), dtype=torch.float32)
        loss = lambda _, b: (w[b] * (net(x[b]).gather(1, a[b, None])[:, 0] - t[b]) ** 2).mean()
    _train(net, (x,), loss, seed, epochs, lr=1e-3)

    def predict(q):
        with torch.no_grad():
            return net(f(q)).double().numpy()
    return predict


def compress(E, tr, k=16):
    """PCA fitted on the training fold only."""
    Z = (E - E[tr].mean(0)) / (E[tr].std(0) + 1e-6)
    _, V = np.linalg.eigh(Z[tr].T @ Z[tr])
    return Z @ V[:, ::-1][:, :k]


def one(cfg):
    torch.set_num_threads(1)
    encoder, gamma, seed, n = cfg
    z = np.load(CACHE)
    rng = np.random.default_rng(seed)
    keep = rng.choice(len(z["X"]), min(n, len(z["X"])), replace=False)
    X, Y0, P = z["X"][keep], z["Y"][keep], z["P"][keep]
    n = len(X)
    m, s = window_stats(X[:, :, None])
    level, zl = (m - m.mean()) / m.std(), (X[:, -1] - m) / s
    e_true = sigmoid(gamma * level + 0.3 * zl)
    a = (rng.random(n) < e_true).astype(int)
    y = Y0 + TAU * a
    d = Data(X[:, :, None], a, y, None)
    half = rng.permutation(z["P"].max() + 1) % 2        # folds split by product, not by window
    folds = [np.flatnonzero(half[P] == k) for k in (0, 1)]
    st = np.stack([m, np.log(s)], 1)
    E = np.load("data/retail_chronos.npy", mmap_mode="r")[keep] if encoder == "chronos" else None
    arms = ("global", "instance", "revin", "revin-denorm", "instance+stats") if encoder == "gru" else ("instance", "revin", "revin-denorm", "instance+stats")
    mu, e = {k: np.zeros((n, 2)) for k in arms}, {k: np.zeros(n) for k in arms}
    for te, tr in (folds, folds[::-1]):
        pc = compress(E, tr) if E is not None else None
        for k in arms:
            if encoder == "gru":
                mu[k][te] = fit_outcome(k, "gru", d, tr, 2, seed)(d.x[te])
                e[k][te] = fit_propensity(k, "gru", d, tr, seed)(d.x[te])
            else:
                F = np.concatenate([pc, st], 1) if k == "instance+stats" else pc
                t = (y - m) / s if k.startswith("revin") else y
                c, r = t[tr].mean(), t[tr].std()
                p = head(F[tr], (t[tr] - c) / r, a[tr], 2, seed, weight=s[tr] ** 2 if k == "revin-denorm" else None)(F[te]) * r + c
                mu[k][te] = m[te, None] + s[te, None] * p if k.startswith("revin") else p
                e[k][te] = sigmoid(head(F[tr], a[tr].astype(float), None, 1, seed)(F[te])[:, 0])
    rows = []
    def add(arm, est, psi):
        rows.append(dict(encoder=encoder, gamma=gamma, seed=seed, n=n, arm=arm, estimator=est, bias=psi.mean() - TAU))
    add("no adjustment", "difference in means", np.array([y[a == 1].mean() - y[a == 0].mean()]))
    for k in arms:
        add(k, "plug-in", mu[k][:, 1] - mu[k][:, 0])
        add(k, "aipw", aipw(y, a, mu[k], e[k]))
    for k in ("instance", "revin", "revin-denorm"):
        add(k + " + stats propensity", "aipw", aipw(y, a, mu[k], e["instance+stats"]))
    add("true propensity (check)", "aipw", aipw(y, a, mu["instance+stats"], e_true))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--encoder", default="chronos")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--build", action="store_true")
    o = ap.parse_args()
    if o.build:
        X, Y, P = build()
        embed(X)
        m, s = window_stats(X[:, :, None])
        r = (Y - m) / s
        print("windows", X.shape, "products", len(np.unique(P)), "zero outcomes", (Y == 0).mean().round(3))
        print("corr(level, outcome)", np.corrcoef(m, Y)[0, 1].round(3),
              "| corr(level, RevIN-normalised outcome)", np.corrcoef(m, r)[0, 1].round(3))
        return
    jobs = [(o.encoder, g, s, o.n) for s in range(o.seeds) for g in (0.0, 0.5, 1.0)]
    t0 = time.time()
    with ProcessPoolExecutor(o.workers) as ex:
        rows = sum(ex.map(one, jobs), [])
    pd.DataFrame(rows).to_csv(f"results/retail_{o.encoder}.csv", index=False)
    print(f"{len(jobs)} jobs, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
