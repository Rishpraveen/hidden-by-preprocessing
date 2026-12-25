"""Treatment plans of K decisions, with treatment-confounder feedback.

Before each decision a block of T values is observed: X_k = m_k + s * z_k, z_k exactly normalised.
Level reacts to treatment (L_{k+1} = L_k + FEEDBACK * A_k) and drives the next treatment and the outcome.
Target: E[Y(1,...,1)] - E[Y(0,...,0)].

If the history holds only normalised blocks and past treatments, sequential regression (g-computation) and its
doubly robust version both converge to the target plus
    beta * E_z{ E[L_1 | A = 1..1, z] - E[L_1 | A = 0..0, z] },
computed here by quadrature. At K = 1 this is Delta of theory.py.

python -m normcausal.sequence --seeds 5 --workers 6
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "1")

import numpy as np
import pandas as pd
import torch
from torch import nn

from .models import _train
from .sims import LEVEL_MEAN, LEVEL_SD, SCALE_BASE, SCALE_LOGSD, TAU, shape_policy, sigmoid

T, FEEDBACK, BETA = 8, -0.3, 1.0
ARMS = ("global", "instance", "instance+stats")


def blocks(rng, n, K):
    u = rng.normal(size=(n, K, T))
    for t in range(1, T):
        u[:, :, t] = 0.7 * u[:, :, t - 1] + u[:, :, t] * np.sqrt(1 - 0.49)
    return (u - u.mean(2, keepdims=True)) / u.std(2, keepdims=True)


def simulate(n, K, gamma, beta=BETA, seed=0):
    rng = np.random.default_rng(seed)
    z, level = blocks(rng, n, K), rng.normal(size=n)
    s = SCALE_BASE * np.exp(SCALE_LOGSD * rng.normal(size=n))
    x, a, L = np.zeros((n, K, T)), np.zeros((n, K), int), level.copy()
    for k in range(K):
        x[:, k] = LEVEL_MEAN + LEVEL_SD * L[:, None] + s[:, None] * z[:, k]
        a[:, k] = rng.random(n) < sigmoid(gamma * L + shape_policy(z[:, k, -1]))
        L = L + FEEDBACK * a[:, k]
    y = 0.5 * z[:, -1, -1] + TAU * a.sum(1) + beta * L + 0.5 * rng.normal(size=n)
    return x, a, y, K * (TAU + beta * FEEDBACK)


def predicted(K, gamma, beta=BETA, seed=123, n=20000):
    z = blocks(np.random.default_rng(seed), n, K)[:, :, -1]
    nodes, w = np.polynomial.hermite_e.hermegauss(80)
    means = []
    for a in (1, 0):
        like = np.tile(w / w.sum(), (n, 1))
        for k in range(K):
            p = sigmoid(gamma * (nodes[None] + FEEDBACK * a * k) + shape_policy(z[:, k])[:, None])
            like = like * (p if a else 1 - p)
        means.append(((like * nodes).sum(1) / like.sum(1)).mean())
    return beta * (means[0] - means[1])


class HistoryNet(nn.Module):
    """GRU over all blocks so far; block statistics enter beside the final state (zeros when hidden)."""

    def __init__(self, k, n_out, hidden=32):
        super().__init__()
        self.enc = nn.GRU(3, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + 2 * k + k - 1, 64), nn.ReLU(), nn.Linear(64, n_out))

    def forward(self, h, c):
        return self.head(torch.cat([self.enc(h)[0][:, -1], c], 1))


def encode(arm, x, a, k, ref):
    """History before decision k (0-based): blocks 0..k and treatments 0..k-1. Scaling constants come from ref."""
    n, xs = len(x), x[:, :k + 1]
    m, s = xs.mean(2), xs.std(2)
    v = (xs - ref.mean()) / ref.std() if arm == "global" else (xs - m[:, :, None]) / s[:, :, None]
    prev = np.concatenate([np.zeros((n, 1)), a[:, :k]], 1)
    start = np.zeros((n, k + 1, T)); start[:, :, 0] = 1
    h = np.stack([v, np.repeat(prev[:, :, None], T, 2), start], -1).reshape(n, (k + 1) * T, 3)
    rm, rs = ref[:, :k + 1].mean(2), np.log(ref[:, :k + 1].std(2))
    st = np.concatenate([(m - rm.mean()) / rm.std(), (np.log(s) - rs.mean()) / rs.std()], 1)
    if arm != "instance+stats":
        st = np.zeros_like(st)
    return torch.tensor(h, dtype=torch.float32), torch.tensor(np.concatenate([st, a[:, :k]], 1), dtype=torch.float32)


def fit(arm, x, a, k, target, seed, epochs, propensity=False):
    torch.manual_seed(seed)
    h, c = encode(arm, x, a, k, x)
    act = torch.tensor(a[:, k])
    net = HistoryNet(k + 1, 1 if propensity else 2)
    if propensity:
        bce, f = nn.BCEWithLogitsLoss(), act.float()
        _train(net, (h,), lambda q, b: bce(q(h[b], c[b])[:, 0], f[b]), seed, epochs)
    else:
        mu, sd = target.mean(), target.std()
        t = torch.tensor((target - mu) / sd, dtype=torch.float32)
        _train(net, (h,), lambda q, b: ((q(h[b], c[b]).gather(1, act[b, None])[:, 0] - t[b]) ** 2).mean(), seed, epochs)

    def predict(xn, an):
        with torch.no_grad():
            o = net(*encode(arm, xn, an, k, x))
            return torch.sigmoid(o[:, 0]).double().numpy() if propensity else o.double().numpy() * sd + mu
    return predict


def run(cfg):
    torch.set_num_threads(1)
    K, gamma, seed, n, epochs = cfg
    x, a, y, truth = simulate(n, K, gamma, seed=3000 + seed)
    folds = np.array_split(np.random.default_rng(seed).permutation(n), 2)
    rows = []
    pred = predicted(K, gamma)
    for arm in ARMS:
        plug, dr = np.zeros((n, 2)), np.zeros((n, 2))
        for te, tr in (folds, folds[::-1]):
            e = [fit(arm, x[tr], a[tr], k, None, seed + 50 + k, epochs, True)(x[te], a[te]) for k in range(K)]
            last = fit(arm, x[tr], a[tr], K - 1, y[tr], seed, epochs)
            for plan in (0, 1):
                f, q = last, [None] * K
                q[-1] = last(x[te], a[te])[:, plan]
                for k in range(K - 2, -1, -1):
                    f = fit(arm, x[tr], a[tr], k, f(x[tr], a[tr])[:, plan], seed + k + 1, epochs)
                    q[k] = f(x[te], a[te])[:, plan]
                plug[te, plan] = q[0]
                psi, w = q[0].copy(), np.ones(len(te))
                for k in range(K):
                    pk = np.clip(e[k] if plan else 1 - e[k], 0.02, 1)
                    w = w * (a[te, k] == plan) / pk
                    psi += w * ((q[k + 1] if k + 1 < K else y[te]) - q[k])
                dr[te, plan] = psi
        for name, v in (("plug-in", plug), ("doubly robust", dr)):
            d = v[:, 1] - v[:, 0]
            rows.append(dict(K=K, gamma=gamma, seed=seed, n=n, arm=arm, estimator=name, bias=d.mean() - truth, truth=truth,
                             predicted=pred if arm == "instance" else 0.0, n_plan1=int(a.all(1).sum()), n_plan0=int((a == 0).all(1).sum())))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--n", type=int, default=8000)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--only", help="K,gamma for a single setting")
    ap.add_argument("--out", default="results/sequence.csv")
    o = ap.parse_args()
    grid = [(1, 1.0), (2, 1.0), (3, 1.0), (4, 1.0), (1, 0.5), (2, 0.5), (4, 0.5), (4, 0.0)]
    if o.only:
        K, g = o.only.split(",")
        grid = [(int(K), float(g))]
    jobs = sorted([(K, g, s, o.n, o.epochs) for s in range(o.seeds) for K, g in grid], reverse=True)   # slowest first
    t0, rows = time.time(), []
    with ProcessPoolExecutor(o.workers) as ex:
        for i, f in enumerate(as_completed([ex.submit(run, j) for j in jobs]), 1):
            rows += f.result()
            pd.DataFrame(rows).to_csv(o.out, index=False)
            print(f"{i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
