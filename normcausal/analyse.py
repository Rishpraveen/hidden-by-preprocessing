"""Tables (mean, 95% t-interval over seeds) and the two main figures from results/*.csv."""
import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .theory import predicted_bias

COL = {"global": "#4477AA", "instance": "#CC3311", "revin": "#CC3311", "instance+stats": "#228833"}


def ci(v):
    v = np.asarray(v, float)
    return stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan


def load(exp):
    fs = sorted(glob.glob(f"results/{exp}_*.csv"))
    return pd.concat(map(pd.read_csv, fs)) if fs else None


def main():
    pd.set_option("display.width", 220, "display.max_rows", 500)
    c = load("controlled")
    if c is not None:
        # Recomputed here so older CSVs pick up the estimator-specific formula.
        key = ["gamma", "beta", "outcome", "estimator"]
        pred = {k: predicted_bias(*k) for k in c[key].drop_duplicates().itertuples(index=False, name=None)}
        c["predicted"] = [pred[k] if arm in ("instance", "revin") else 0.0
                          for *k, arm in c[key + ["arm"]].itertuples(index=False, name=None) for k in [tuple(k)]]
        t = c.groupby(["outcome", "backbone", "beta", "gamma", "estimator", "arm"]).agg(
            predicted=("predicted", "first"), bias=("bias", "mean"), ci95=("bias", ci), seeds=("bias", "size")).round(3)
        t.to_csv("results/table_controlled.csv")
        print(t.to_string())
        q = c[c.beta == 1]
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
        for x, out in zip(ax, ("exogenous", "next")):
            d = q[(q.outcome == out) & (q.backbone == "gru") & (q.estimator == "plug-in")]
            for arm, g in d.groupby("arm"):
                s = g.groupby("gamma").bias.agg(["mean", ci])
                x.errorbar(s.index, s["mean"], s["ci"], marker="o", ls="none", color=COL[arm], label=arm, capsize=3)
                if arm in ("instance", "revin"):
                    x.plot(s.index, g.groupby("gamma").predicted.first(), color=COL[arm], lw=1, label="predicted")
            x.axhline(0, color="0.6", lw=.8)
            x.set(title={"exogenous": "Separate outcome (z-score)", "next": "Next value (RevIN)"}[out],
                  xlabel="confounding strength (level to treatment)", ylabel="ATE bias")
            x.legend(frameon=False, fontsize=8)
        fig.tight_layout(); fig.savefig("results/fig_controlled.png", dpi=180)
    u = load("tumour")
    if u is not None:
        m = ["rmse_factual", "rmse_cf", "rmse_effect", "ate_bias_both"]
        g = u.groupby(["backbone", "gamma", "arm"])[m]
        t = g.mean().round(3).join(g.agg(ci).round(3).add_suffix("_ci"))
        t["seeds"] = g.size()
        t.to_csv("results/table_tumour.csv")
        print(t.to_string())
        fig, ax = plt.subplots(1, u.backbone.nunique(), figsize=(9, 3.6), sharey=True, squeeze=False)
        for x, (b, d) in zip(ax[0], u.groupby("backbone")):
            for arm, h in d.groupby("arm"):
                s = h.groupby("gamma").rmse_effect.agg(["mean", ci])
                x.errorbar(s.index, s["mean"], s["ci"], marker="o", capsize=3, color=COL[arm], label=arm,
                           ls="--" if arm == "revin" else "-")
            x.set(title=b, xlabel="confounding strength", ylabel="effect RMSE (% of max volume)")
            x.legend(frameon=False, fontsize=8)
        fig.tight_layout(); fig.savefig("results/fig_tumour.png", dpi=180)
    r = load("retail")
    if r is not None:
        t = r.groupby(["encoder", "n", "gamma", "arm", "estimator"]).agg(
            bias=("bias", "mean"), ci95=("bias", ci), seeds=("bias", "size")).round(3)
        t.to_csv("results/table_retail.csv")
        print(t.to_string())


if __name__ == "__main__":
    main()
