"""Is X5 treatment predictable from anything recorded before the message? Out-of-fold classifier test, plus sample ratio.

Under random assignment the out-of-fold AUC is 0.5. First redemption dates after the last purchase week are masked,
because redemptions after the message are outcomes, not covariates.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict


def auc_test(F, a, seed=0):
    m = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.05, random_state=seed)
    p = cross_val_predict(m, F, a, cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
    auc, n1, n0 = roc_auc_score(a, p), int(a.sum()), int((1 - a).sum())
    se = np.sqrt((n1 + n0 + 1) / (12 * n1 * n0))
    return auc, se, 2 * stats.norm.sf(abs(auc - 0.5) / se)


def main():
    z = np.load("data/x5/weekly.npz")
    X, a = z["X"], z["a"]
    t = pd.read_csv("data/x5/uplift_train.csv.gz")
    assert (t.treatment_flg.to_numpy() == a).all(), "row order differs"
    c = t[["client_id"]].merge(pd.read_csv("data/x5/clients.csv.gz", parse_dates=["first_issue_date", "first_redeem_date"]), how="left")
    end = pd.Timestamp("2019-03-18")
    red = c.first_redeem_date.where(c.first_redeem_date <= end)
    day = lambda s: (s - pd.Timestamp("2017-01-01")).dt.total_seconds() / 86400
    F = np.column_stack([X, X.mean(1), X.std(1), (X == 0).mean(1), c.age.clip(10, 100), c.gender.astype("category").cat.codes, day(c.first_issue_date), day(red)])
    rows = [("sample ratio (share treated)", a.mean(), 0.5 / np.sqrt(len(a)), stats.binomtest(int(a.sum()), len(a), 0.5).pvalue)]
    rows.append(("AUC, purchases and client record", *auc_test(F, a)))
    planted = (np.random.default_rng(0).random(len(a)) < 1 / (1 + np.exp(-0.1 * stats.zscore(np.log1p(X.mean(1)))))).astype(int)
    rows.append(("AUC, planted weak dependence (power check)", *auc_test(F, planted)))
    r = pd.DataFrame(rows, columns=["check", "value", "se", "p"])
    r.to_csv("results/table_x5_randomisation.csv", index=False)
    print(r.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
