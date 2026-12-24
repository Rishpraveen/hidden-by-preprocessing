"""X5 RetailHero: weekly spend before the message, plus checks that treatment looks randomised."""
import duckdb
import numpy as np
import pandas as pd
from scipy import stats

P = "data/x5/"


def main():
    db = duckdb.connect()
    db.execute("SET threads=6; SET memory_limit='8GB'")
    db.execute(f"""CREATE TABLE tx AS SELECT p.client_id, transaction_id, min(transaction_datetime) AS ts, min(purchase_sum) AS amt
        FROM read_csv('{P}purchases.csv.gz', header=true, columns={{'client_id':'VARCHAR','transaction_id':'VARCHAR',
          'transaction_datetime':'TIMESTAMP','r1':'DOUBLE','r2':'DOUBLE','r3':'DOUBLE','r4':'DOUBLE','purchase_sum':'DOUBLE',
          'store_id':'VARCHAR','product_id':'VARCHAR','product_quantity':'DOUBLE','t1':'DOUBLE','t2':'DOUBLE'}}) p
        SEMI JOIN read_csv('{P}uplift_train.csv.gz', header=true) t ON p.client_id = t.client_id
        GROUP BY 1, 2""")
    lo, hi, n = db.execute("SELECT min(ts), max(ts), count(*) FROM tx").fetchone()
    print("transactions", n, "from", lo, "to", hi)
    end = pd.Timestamp(hi).normalize() + pd.Timedelta(days=1)
    T = (end - pd.Timestamp(lo).normalize()).days // 7
    w = db.execute(f"""SELECT client_id, {T} - 1 - (date_diff('day', ts::DATE, DATE '{end.date()}') - 1) // 7 AS wk,
        sum(amt) AS spend FROM tx GROUP BY 1, 2""").df()
    t = pd.read_csv(P + "uplift_train.csv.gz").merge(pd.read_csv(P + "clients.csv.gz"), on="client_id", how="left")
    s = w[w.wk >= 0].pivot(index="client_id", columns="wk", values="spend").reindex(index=t.client_id, columns=range(T))
    X = np.log1p(s.fillna(0).clip(lower=0).to_numpy())
    a, y = t.treatment_flg.to_numpy(), t.target.to_numpy()
    np.savez(P + "weekly.npz", X=X, a=a, y=y)
    print("clients", len(t), "weeks", T, "share of zero weeks", (X == 0).mean().round(3), "all-zero", (X == 0).all(1).mean().round(4))
    print("mean log-spend by week", X.mean(0).round(2))
    d = y[a == 1].mean() - y[a == 0].mean()
    se = np.sqrt(sum(y[a == k].var() / (a == k).sum() for k in (0, 1)))
    print(f"treated share {a.mean():.4f}; trial effect {d:.4f} (se {se:.4f}); target rate {y.mean():.3f}")
    m, sd = X.mean(1), X.std(1)
    first = pd.to_datetime(t.first_issue_date).astype("int64").to_numpy() / 1e18
    print("balance: standardised difference, p")
    cov = dict(level=m, scale=sd, last_week=X[:, -1], active_weeks=(X > 0).sum(1), age=t.age.clip(10, 100),
               female=t.gender == "F", male=t.gender == "M", card_age=first, redeemed_before=pd.to_datetime(t.first_redeem_date) < end)   # later dates are post-treatment
    for k, v in cov.items():
        v = np.asarray(v, float)
        print(f"  {k:13s} {(v[a == 1].mean() - v[a == 0].mean()) / v.std():+.4f}  {stats.ttest_ind(v[a == 1], v[a == 0]).pvalue:.3f}")
    Z = np.c_[X, np.column_stack([np.asarray(v, float) for v in cov.values()])]
    Z = np.c_[np.ones(len(Z)), (Z - Z.mean(0)) / Z.std(0)]
    r = a - Z @ np.linalg.lstsq(Z, a, rcond=None)[0]
    k = np.linalg.matrix_rank(Z) - 1
    F = ((a - a.mean()) @ (a - a.mean()) - r @ r) / k / (r @ r / (len(a) - k - 1))
    print(f"joint F test, all weeks and covariates: F = {F:.3f}, p = {stats.f.sf(F, k, len(a) - k - 1):.3f}")
    q = pd.qcut(m, 5, labels=False)
    print("target rate and effect by level quintile:")
    for i in range(5):
        g = q == i
        print(f"  {i} level {m[g].mean():.2f}  target {y[g].mean():.3f}  effect {y[g & (a == 1)].mean() - y[g & (a == 0)].mean():+.4f}")


if __name__ == "__main__":
    main()
