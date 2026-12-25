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


def x5_embeddings():
    """Same question for frozen Chronos-Bolt embeddings of X5, before and after compression."""
    from sklearn.linear_model import Ridge

    from .retail import compress
    X = np.load("data/x5/weekly.npz")["X"]
    i = np.sort(np.random.default_rng(0).permutation(len(X))[:20000])
    E, m = np.load("data/x5/chronos.npy", mmap_mode="r")[i], X[i].mean(1)
    tr = np.random.default_rng(1).random(len(i)) < 0.7
    Z = (E - E[tr].mean(0)) / (E[tr].std(0) + 1e-6)
    out = [("all embedding features, ridge", r2_score(m[~tr], Ridge(100).fit(Z[tr], m[tr]).predict(Z[~tr])))]
    for k in (16, 64):
        pc = compress(E, np.flatnonzero(tr), k)
        f = HistGradientBoostingRegressor(max_iter=300, random_state=0).fit(pc[tr], m[tr])
        out.append((f"{k} components, boosted", r2_score(m[~tr], f.predict(pc[~tr]))))
    t = pd.DataFrame(out, columns=["x5_input", "r2_level"])
    t.to_csv("results/table_leakage_chronos.csv", index=False)
    print(t.round(3).to_string(index=False))


def main():
    r, q = np.load("data/retail_windows.npz"), np.load("data/x5/weekly.npz")
    t = pd.DataFrame([("controlled simulator", r2(controlled(20000, 1, 1).x)),
                      ("tumour growth, gamma 8 (with past doses)", r2(tumour(10000, 8).x)),
                      ("Online Retail II", r2(r["X"][:, :, None], r["P"])),
                      ("X5 shoppers", r2(q["X"][:, :, None]))], columns=["dataset", "r2_level_from_normalised_window"])
    t.to_csv("results/table_leakage.csv", index=False)
    print(t.round(3).to_string(index=False))
    x5_embeddings()


if __name__ == "__main__":
    main()
