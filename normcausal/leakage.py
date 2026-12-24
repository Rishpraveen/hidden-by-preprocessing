"""How much of the level survives normalisation? Held-out R^2 of level predicted from the
normalised window. Near 0: level is hidden. Near 1: shape gives it away and little bias is possible."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score

from .models import window_stats
from .sims import controlled, tumour


def r2(x, groups=None, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    i = rng.permutation(len(x))[:n]
    x, g = x[i], (i if groups is None else groups[i])
    m, s = window_stats(x)
    Z = np.c_[(x[:, :, 0] - m[:, None]) / s[:, None], x[:, :, 1:].reshape(len(x), -1)]
    te = rng.random(g.max() + 1)[g] < 0.3
    f = HistGradientBoostingRegressor(max_iter=300, random_state=0).fit(Z[~te], m[~te])
    return r2_score(m[te], f.predict(Z[te]))


def main():
    r, q = np.load("data/retail_windows.npz"), np.load("data/x5/weekly.npz")
    t = pd.DataFrame([("controlled simulator", r2(controlled(20000, 1, 1).x)),
                      ("tumour growth, gamma 8 (with past doses)", r2(tumour(10000, 8).x)),
                      ("Online Retail II", r2(r["X"][:, :, None], r["P"])),
                      ("X5 shoppers", r2(q["X"][:, :, None]))], columns=["dataset", "r2_level_from_normalised_window"])
    t.to_csv("results/table_leakage.csv", index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
