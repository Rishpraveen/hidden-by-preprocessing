"""Second, independent estimate of the Labor Surplus Area study (explore/natural_data), written without its analysis code.

Same table of county-years; different estimators: pooled least squares with year-specific slopes, and extremely randomised trees with
folds by state. The outcome precedes the listing, so the true effect is zero. Needs data/natural/lsa/panel.parquet.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor


def main():
    d = pd.read_parquet("data/natural/lsa/panel.parquet")
    d = d[(d.fy != 2023) & ~((d.fy == 2018) & (d.fips.str[:2] == "48")) & d.y1.notna()].reset_index(drop=True)
    X = d.filter(regex=r"^x\d\d$").to_numpy(float)
    m, s, a, y = X.mean(1), X.std(1), d.a.to_numpy(float), d.y1.to_numpy(float)
    Z, st = (X - m[:, None]) / s[:, None], d.fips.str[:2].astype(int).to_numpy()
    years = pd.get_dummies(d.fy).to_numpy(float)
    fold = np.random.default_rng(1).integers(0, 5, 100)[st]

    def effect(ra, ry):
        b = (ra * ry).sum() / (ra ** 2).sum()
        u = ra * (ry - b * ra)
        return b, np.sqrt(sum(u[st == k].sum() ** 2 for k in np.unique(st))) / (ra ** 2).sum()

    def least_squares(F):
        W = np.hstack([years[:, [k]] * np.column_stack([np.ones(len(F)), F]) for k in range(years.shape[1])])
        return effect(*(v - W @ np.linalg.lstsq(W, v, rcond=None)[0] for v in (a, y)))

    def forest(F):
        G, r = np.column_stack([F, d.fy]), [np.zeros(len(a)), np.zeros(len(a))]
        for k in range(5):
            t, e = fold != k, fold == k
            for v, o in zip((a, y), r):
                o[e] = v[e] - ExtraTreesRegressor(200, min_samples_leaf=10, max_features=.5, n_jobs=3, random_state=0).fit(G[t], v[t]).predict(G[e])
        return effect(*r)

    rows = []
    for arm, F in (("raw", X), ("z", Z), ("z+stats", np.column_stack([Z, m, np.log(s)]))):
        for name, f in (("least squares", least_squares), ("extra trees", forest)):
            b, se = f(F)
            rows.append(dict(arm=arm, learner=name, est=b, se=se, lo=b - 2.02 * se, hi=b + 2.02 * se, n=len(d)))
    r = pd.DataFrame(rows)
    r.to_csv("results/lsa_check.csv", index=False)
    print(r.round(2).to_string())


if __name__ == "__main__":
    main()
