"""Write every number in paper/main.tex from results/*.csv, so nothing is copied by hand."""
import glob
import os

import pandas as pd

from .analyse import ci, load

OUT = "paper/tables/"
ARM = {"global": "Global scaling", "instance": "Window $z$-score", "revin": "RevIN (normalised loss)", "revin-denorm": "RevIN (usual loss)", "instance+stats": "$z$-score + statistics",
       "no adjustment": "No adjustment", "instance + stats propensity": "$z$-score, statistics in propensity only (AIPW)",
       "revin + stats propensity": "RevIN (normalised loss), statistics in propensity only (AIPW)",
       "revin-denorm + stats propensity": "RevIN (usual loss), statistics in propensity only (AIPW)", "true propensity (check)": "True propensity (AIPW, check)"}


def cell(v, d=3):
    return f"{v.mean():.{d}f}\\,{{\\scriptsize$\\pm${ci(v):.{d}f}}}"


def write(name, head, rows, spec):
    body = " \\\\\n".join(" & ".join(r) for r in rows)
    open(OUT + name, "w").write(f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body} \\\\\n\\bottomrule\n\\end{{tabular}}\n")


def effect_table(name, r, cols, scale=1, d=3):
    g = r[r.gamma == 1.0]
    pick = [("no adjustment", None), ("global", "plug-in"), ("instance", "plug-in"), ("revin", "plug-in"), ("revin-denorm", "plug-in"),
            ("instance", "aipw"), ("instance+stats", "plug-in"), ("instance+stats", "aipw"),
            ("instance + stats propensity", "aipw"), ("true propensity (check)", "aipw")]
    rows = []
    for arm, est in pick:
        c = []
        for enc in cols:
            v = g[(g.encoder == enc) & (g.arm == arm) & ((g.estimator == est) if est else True)].bias * scale
            c.append(cell(v, d) if len(v) else "--")
        if any(x != "--" for x in c):
            twice = est and sum(a == arm for a, _ in pick) > 1
            rows.append([ARM[arm] + (" (AIPW)" if twice and est == "aipw" else "")] + c)
    write(name, "Adjustment & " + " & ".join(cols.values()), rows, "l" + "r" * len(cols))


def sequence_table():
    d = pd.read_csv("results/sequence.csv")
    d = d[d.gamma == 1.0]
    rows = []
    for K, g in d.groupby("K"):
        c = lambda arm, est: cell(g[(g.arm == arm) & (g.estimator == est)].bias, 2)
        rows.append([str(K), f"{g.truth.iloc[0]:.1f}", f"{g[g.arm == 'instance'].predicted.iloc[0]:.2f}", c("instance", "plug-in"), c("instance", "doubly robust"),
                     c("instance+stats", "plug-in"), c("instance+stats", "doubly robust"), c("global", "plug-in")])
    write("sequence.tex", " & & & \\multicolumn{2}{c}{Window $z$-score} & \\multicolumn{2}{c}{$z$-score + statistics} & Global \\\\\n"
          "$K$ & Effect & Predicted & regression & doubly robust & regression & doubly robust & regression", rows, "rrrrrrrr")


def control_table():
    d = pd.read_csv("results/tumour_control.csv")
    rows = [[ARM[a]] + [cell(d[(d.arm == a) & (d.final_decision == f)][m], 2) for m in ("ate_bias", "rmse_effect") for f in ("policy", "randomised")]
            for a in ("global", "instance", "revin", "revin-denorm", "instance+stats")]
    write("tumour_control.tex", " & \\multicolumn{2}{c}{Bias of average effect} & \\multicolumn{2}{c}{Error of individual effects} \\\\\n"
          "Input & policy & randomised & policy & randomised", rows, "lrrrr")


def placebo_table():
    d = pd.read_csv("results/placebo.csv")
    rows = []
    for st, name in (("controlled", "Simulator"), ("retail", "Shop sales")):
        for arm, lab in (("z-score", "Window $z$-score"), ("z-score + statistics", "$z$-score + statistics")):
            q = d[(d.study == st) & (d.arm == arm)]
            rows.append([name, lab] + [cell(q[q.gamma == g][c]) for g in (0.5, 1.0) for c in ("predicted", "bias")])
    write("placebo.tex", " & & \\multicolumn{2}{c}{$\\gamma=0.5$} & \\multicolumn{2}{c}{$\\gamma=1$} \\\\\n"
          "Data & Input & from placebo & actual bias & from placebo & actual bias", rows, "llrrrr")


def lsa_table():
    d = pd.read_csv("explore/natural_data/results.csv")
    d = d[(d.study == "A") & (d.kind == "estimate")]
    lab = {"none": "No adjustment", "raw": "Raw window", "z": "Window $z$-score", "z+stats": "$z$-score + statistics", "revin": "RevIN (normalised loss)",
           "emb": "Frozen Chronos-Bolt", "emb+stats": "Frozen Chronos-Bolt + statistics"}
    rows = []
    for a, l in lab.items():
        q = lambda y, k: d[(d.arm == a) & (d.outcome == y) & (d.learner == k)].iloc[0]
        rows.append([l] + [f"{v.est:.2f} {{\\scriptsize[{v.lo:.2f}, {v.hi:.2f}]}}" for y in ("Y1 unemployment", "Y2 poverty") for k in ("linear", "boosted") for v in [q(y, k)]])
    write("lsa.tex", " & \\multicolumn{2}{c}{Unemployment} & \\multicolumn{2}{c}{Poverty} \\\\\n"
          "Adjustment & linear & boosted trees & linear & boosted trees", rows, "lrrrr")


def main():
    os.makedirs(OUT, exist_ok=True)
    sequence_table()
    control_table()
    placebo_table()
    lsa_table()
    c = pd.read_csv("results/table_controlled.csv")
    rows = []
    for out, arm in (("exogenous", "instance"), ("next", "revin"), ("next", "revin-denorm")):
        for est in ("plug-in", "aipw"):
            for b in ("gru", "transformer"):
                q = c[(c.outcome == out) & (c.arm == arm) & (c.estimator == est) & (c.backbone == b) & (c.beta == 1)].set_index("gamma")
                rows.append([ARM[arm], est.replace("aipw", "AIPW"), {"gru": "GRU", "transformer": "Transformer"}[b]] +
                            [f"{q.predicted[k]:.2f} / {q.bias[k]:.2f}\\,{{\\scriptsize$\\pm${q.ci95[k]:.2f}}}" for k in (0.5, 1.0, 1.5)])
    write("controlled.tex", "Input & Estimator & Backbone & $\\gamma=0.5$ & $\\gamma=1$ & $\\gamma=1.5$", rows, "lllrrr")
    t = load("tumour")
    bb = {"gru": "GRU", "transformer": "Transformer", "crn": "CRN-style", "ct_official": "Causal Transf."}
    rows = [[ARM[a]] + [cell(v, 2) if len(v := t[(t.arm == a) & (t.backbone == b) & (t.gamma == 8)].rmse_effect) else "--" for b in bb]
            for a in ("global", "instance", "revin", "revin-denorm", "instance+stats")]
    write("tumour.tex", "Input & " + " & ".join(bb.values()), rows, "lrrrr")
    enc = {"gru": "GRU", "chronos": "Frozen Chronos-Bolt"}
    effect_table("retail.tex", load("retail"), enc)
    x5 = load("x5")
    if x5 is not None:
        have = set(x5.encoder)
        effect_table("x5.tex", x5, {k: v for k, v in enc.items() if k in have}, 100, 2)
    n = pd.read_csv("results/table_nsw.csv")
    lab = {"none": "No earnings", "instance": "$z$-scored earnings", "raw": "Raw earnings", "instance+stats": "$z$-score + statistics"}
    rows = []
    for a, l in lab.items():
        r = [l]
        for s in ("cps_controls", "psid_controls"):
            for k in ("linear", "boosted"):
                q = n[(n.source == s) & (n.method == f"{k}|{a}")].iloc[0]
                r.append(f"{q.error:.0f} {{\\scriptsize[{q.lo:.0f}, {q.hi:.0f}]}}")
        rows.append(r)
    write("nsw.tex", "Covariates & CPS, linear & CPS, boosted & PSID, linear & PSID, boosted", rows, "lrrrr")


if __name__ == "__main__":
    main()
