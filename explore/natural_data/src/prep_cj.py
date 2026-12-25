"""Build the household x campaign table for design B. Prints no outcome."""
import sys
import numpy as np, pandas as pd, pyreadr
R = sys.argv[1]; rd = lambda f: list(pyreadr.read_r(f"{R}/raw/{f}").values())[0]
c, desc, t = rd("campaigns.rda"), rd("campaign_descriptions.rda"), rd("transactions.rds")
day = t.transaction_timestamp.dt.normalize(); hh = np.sort(t.household_id.unique()); rows = []
for k in ("8", "13", "18"):
    s = pd.Timestamp(desc.loc[desc.campaign_id.astype(str) == k, "start_date"].iloc[0])
    back = (s - day).dt.days                         # 1 = the day before the start
    w = (back - 1) // 7                              # 0..3 outcome weeks, 4..15 history
    g = t[(back >= 1) & (w < 16)].assign(w=w).groupby(["household_id", "w"]).sales_value.sum().unstack(fill_value=0).reindex(index=hh, columns=range(16), fill_value=0)
    v = g.to_numpy(); X = np.log1p(v[:, 15:3:-1])    # oldest first
    d = pd.DataFrame(X, columns=[f"x{i:02d}" for i in range(12)]); d["ylog"] = np.log1p(v[:, :4]).mean(1); d["ydol"] = v[:, :4].mean(1)
    d["hh"], d["campaign"] = hh, int(k); d["a"] = d.hh.isin(c.household_id[c.campaign_id.astype(str) == k]).astype(int)
    rows.append(d[(X > 0).sum(1) >= 4]); print(k, s.date(), "households", len(rows[-1]), "treated", int(rows[-1].a.sum()))
pd.concat(rows).reset_index(drop=True).to_parquet(f"{R}/panel.parquet")
