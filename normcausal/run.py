"""python -m normcausal.run {controlled|tumour} --backbone gru --seeds 5 --workers 5"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "1")

import numpy as np
import pandas as pd
import torch

from .models import aipw, fit_outcome, fit_propensity
from .sims import controlled, tumour
from .theory import predicted_bias


def run_controlled(cfg):
    torch.set_num_threads(1)
    outcome, gamma, beta, backbone, seed, n, epochs, denorm = cfg
    d = controlled(n, gamma, beta, outcome, seed=1000 + seed)
    folds = np.array_split(np.random.default_rng(seed).permutation(n), 2)
    truth = (d.y_cf[:, 1] - d.y_cf[:, 0]).mean()
    main = "instance" if outcome == "exogenous" else "revin-denorm" if denorm else "revin"
    arms = (main, "instance+stats") if denorm else ("global", main, "instance+stats")
    mu = {k: np.zeros((n, 2)) for k in arms}
    e = {k: np.zeros(n) for k in arms}
    for te, tr in (folds, folds[::-1]):                     # two-fold cross-fitting
        for k in arms:
            mu[k][te] = fit_outcome(k, backbone, d, tr, 2, seed, epochs)(d.x[te])
            e[k][te] = fit_propensity(k, backbone, d, tr, seed, epochs)(d.x[te])
    rows = []
    def add(arm, est, psi):
        rows.append(dict(outcome=outcome, gamma=gamma, beta=beta, backbone=backbone, seed=seed, n=n, arm=arm,
                         estimator=est, bias=psi.mean() - truth, se=psi.std() / np.sqrt(n),
                         predicted=predicted_bias(gamma, beta, outcome, est, "denorm" if denorm else "normalised") if arm == main else 0.0))
    for k in arms:
        add(k, "plug-in", mu[k][:, 1] - mu[k][:, 0])
        add(k, "aipw", aipw(d.y, d.a, mu[k], e[k]))
    add(main + " + stats propensity", "aipw", aipw(d.y, d.a, mu[main], e["instance+stats"]))
    return rows


def run_tumour(cfg):
    torch.set_num_threads(1)
    gamma, backbone, seed, n, epochs, denorm = cfg
    tr, te = tumour(n, gamma, seed=2000 + seed), tumour(2000, gamma, seed=9000 + seed)
    vmax = np.pi / 6 * 13 ** 3
    rows = []
    for arm in (("revin-denorm",) if denorm else ("global", "instance", "revin", "instance+stats")):
        p = fit_outcome(arm, backbone, tr, np.arange(n), 4, seed, epochs)(te.x)
        err = (p - te.y_cf) / vmax * 100
        eff = ((p[:, 1:] - p[:, :1]) - (te.y_cf[:, 1:] - te.y_cf[:, :1])) / vmax * 100
        fact = np.arange(len(te.a)) , te.a
        rows.append(dict(gamma=gamma, backbone=backbone, seed=seed, n=n, arm=arm,
                         rmse_factual=np.sqrt((err[fact] ** 2).mean()), rmse_cf=np.sqrt((err ** 2).mean()),
                         rmse_effect=np.sqrt((eff ** 2).mean()), ate_bias_both=eff[:, 2].mean(),
                         true_ate_both=(te.y_cf[:, 3] - te.y_cf[:, 0]).mean() / vmax * 100))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["controlled", "tumour"])
    ap.add_argument("--backbone", default="gru")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--denorm", action="store_true", help="RevIN with the loss after de-normalising")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out")
    o = ap.parse_args()
    if o.exp == "controlled":
        grid = [(g, 1.0) for g in (0.0, 0.5, 1.0, 1.5)] + [(1.5, 0.0)]
        jobs = [(y, g, b, o.backbone, s, o.n, o.epochs, o.denorm) for s in range(o.first_seed, o.seeds)
                for y in (("next",) if o.denorm else ("exogenous", "next")) for g, b in grid]
        fn = run_controlled
    else:
        jobs = [(g, o.backbone, s, o.n, o.epochs, o.denorm) for s in range(o.first_seed, o.seeds) for g in (0, 4, 8)]
        fn = run_tumour
    if o.smoke:
        jobs = jobs[-1:]
    out = o.out or f"results/{o.exp}_{o.backbone}{'_denorm' if o.denorm else ''}.csv"
    t0, rows = time.time(), []
    with ProcessPoolExecutor(o.workers) as ex:
        for i, f in enumerate(as_completed([ex.submit(fn, j) for j in jobs]), 1):
            rows += f.result()
            pd.DataFrame(rows).to_csv(out, index=False)
            print(f"{i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
