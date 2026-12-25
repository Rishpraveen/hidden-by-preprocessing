"""Is the tumour error caused by confounding? Same histories and test set; only the training decision is policy-driven or a coin flip.

Also reports the average-effect bias, which is what the theory is about, and the error of always predicting no effect.
python -m normcausal.tumour_control --workers 4
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(k, "1")

import numpy as np
import pandas as pd
import torch

from .analyse import ci
from .models import fit_outcome
from .sims import D_MAX, tumour, volume


def run(cfg):
    torch.set_num_threads(1)
    seed, randomised, arm, n, epochs = cfg
    tr, te = tumour(n, 8, seed=2000 + seed, randomise_last=randomised), tumour(2000, 8, seed=9000 + seed)
    p = fit_outcome(arm, "gru", tr, np.arange(n), 4, seed, epochs)(te.x)
    f = lambda v: (v[:, 1:] - v[:, :1]) / volume(D_MAX) * 100
    e = f(p) - f(te.y_cf)
    return dict(seed=seed, final_decision="randomised" if randomised else "policy", arm=arm, rmse_effect=np.sqrt((e ** 2).mean()),
                ate_bias=e[:, 2].mean(), true_ate=f(te.y_cf)[:, 2].mean(), rmse_zero=np.sqrt((f(te.y_cf) ** 2).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    o = ap.parse_args()
    jobs = [(s, r, a, 4000, 30) for s in range(o.seeds) for r in (False, True) for a in ("global", "instance", "revin", "revin-denorm", "instance+stats")]
    rows = []
    with ProcessPoolExecutor(o.workers) as ex:
        for f in as_completed([ex.submit(run, j) for j in jobs]):
            rows.append(f.result())
            pd.DataFrame(rows).to_csv("results/tumour_control.csv", index=False)
    d = pd.DataFrame(rows)
    print(d.groupby(["arm", "final_decision"])[["rmse_effect", "ate_bias"]].agg(["mean", ci]).round(3).to_string())
    print("true ATE", round(d.true_ate.mean(), 3), "| predicting no effect", round(d.rmse_zero.mean(), 3))


if __name__ == "__main__":
    main()
