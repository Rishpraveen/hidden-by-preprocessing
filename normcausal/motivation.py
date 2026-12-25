"""The opening example: how much of a price rise survives scaling each three-price history by its own mean and SD?

Prices follow the description of the TCMN prototype's synthetic orders (commit fccf4a7): first price uniform on 400-5000, then relative
steps N(0, 0.05) and N(0.02, 0.08); the relative size of the last step drives cancellation there. Written from scratch; no TCMN code is used.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score


def main(n=20000):
    rows = []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        p1 = rng.uniform(400, 5000, n)
        rise = rng.normal(0.02, 0.08, n)
        p2 = p1 * (1 + rng.normal(0, 0.05, n))
        P = np.column_stack([p1, p2, p2 * (1 + rise)])
        m, s = P.mean(1), P.std(1) + 1e-6
        Z = (P - m[:, None]) / s[:, None]
        cut = n // 2
        for arm, F in (("z-score", Z), ("z-score + statistics", np.column_stack([Z, m, np.log(s)]))):
            f = lambda t: HistGradientBoostingRegressor(random_state=0).fit(F[:cut], t[:cut]).predict(F[cut:])
            up = rise > 0
            rows.append(dict(seed=seed, arm=arm, r2_rise=r2_score(rise[cut:], f(rise)),
                             r2_size_given_direction=r2_score(np.abs(rise)[cut:][up[cut:]], HistGradientBoostingRegressor(random_state=0).fit(
                                 F[:cut][up[:cut]], np.abs(rise)[:cut][up[:cut]]).predict(F[cut:][up[cut:]]))))
    d = pd.DataFrame(rows)
    d.to_csv("results/motivation.csv", index=False)
    print(d.groupby("arm")[["r2_rise", "r2_size_given_direction"]].agg(["mean", "min", "max"]).round(3).to_string())


if __name__ == "__main__":
    main()
