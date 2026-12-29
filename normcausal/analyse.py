"""Tables (mean, 95% t-interval over seeds) and the two main figures from results/*.csv."""
import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .theory import predicted_bias

COL = {"global": "#4477AA", "instance": "#CC3311", "revin": "#CC3311", "revin-denorm": "#EE7733", "instance+stats": "#228833"}


def ci(v):
    v = np.asarray(v, float)
    return stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan


def load(exp):
    """All result files of a study. The *_denorm reruns repeat arms of the main run, so only their new arms are kept.
    The *_control and *_placebo files hold other analyses with their own columns, so they are left out."""
    fs = [f for f in sorted(glob.glob(f"results/{exp}_*.csv")) if not f.endswith(("_control.csv", "_placebo.csv"))]
    if not fs:
        return None
    ds = []
    for f in fs:
        d = pd.read_csv(f)
        ds.append(d[d.arm.str.startswith("revin-denorm")] if f.endswith("_denorm.csv") else d)
    d = pd.concat(ds, ignore_index=True)
    key = [k for k in ("encoder", "backbone", "outcome", "beta", "gamma", "n", "seed", "arm", "estimator") if k in d]
    assert not d.duplicated(key).any(), f"{exp}: a configuration appears twice"
    return d


def main():
    pd.set_option("display.width", 220, "display.max_rows", 500)
    c = load("controlled")
    if c is not None:
        # Recomputed here so older CSVs pick up the estimator-specific formula.
        c["loss"] = np.where(c.arm == "revin-denorm", "denorm", "normalised")
        key = ["gamma", "beta", "outcome", "estimator", "loss"]
        pred = {k: predicted_bias(*k) for k in c[key].drop_duplicates().itertuples(index=False, name=None)}
        c["predicted"] = [pred[k] if arm in ("instance", "revin", "revin-denorm") else 0.0
                          for *k, arm in c[key + ["arm"]].itertuples(index=False, name=None) for k in [tuple(k)]]
        t = c.groupby(["outcome", "backbone", "beta", "gamma", "estimator", "arm"]).agg(
            predicted=("predicted", "first"), bias=("bias", "mean"), ci95=("bias", ci), seeds=("bias", "size")).round(3)
        t.to_csv("results/table_controlled.csv")
        print(t.to_string())
        q = c[c.beta == 1]
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
        for x, out in zip(ax, ("exogenous", "next")):
            d = q[(q.outcome == out) & (q.backbone == "gru") & (q.estimator == "plug-in")]
            for arm, g in d[d.arm.isin(COL)].groupby("arm"):
                s = g.groupby("gamma").bias.agg(["mean", ci])
                x.errorbar(s.index, s["mean"], s["ci"], marker="o", ls="none", color=COL[arm], label=arm, capsize=3)
                if arm in ("instance", "revin", "revin-denorm"):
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
            for arm, h in d[d.arm.isin(COL)].groupby("arm"):
                s = h.groupby("gamma").rmse_effect.agg(["mean", ci])
                x.errorbar(s.index, s["mean"], s["ci"], marker="o", capsize=3, color=COL[arm], label=arm,
                           ls="--" if arm.startswith("revin") else "-")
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
