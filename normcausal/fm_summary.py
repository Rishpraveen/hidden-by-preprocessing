"""Pretrained models: what their embeddings keep, the bias this causes on X5, and whether the placebo check predicts it.

Reads explore/fm_sweep/results/{sweep,bias}.csv and results/x5_placebo.csv. Writes paper/tables/models.tex and results/fig_models.png.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .analyse import ci
from .paper_tables import cell, write

NAME = {"chronos-bolt-tiny": "Chronos-Bolt tiny", "chronos-bolt-small": "Chronos-Bolt small", "chronos-bolt-base": "Chronos-Bolt base", "chronos-2": "Chronos-2",
        "chronos-3-tiny": "Chronos-3 tiny", "chronos-3-small": "Chronos-3 small", "chronos-t5-small": "Chronos-T5 small", "timesfm-2.5-200m": "TimesFM 2.5",
        "moirai-1.1-small": "Moirai 1.1 small", "moirai-2.0-small": "Moirai 2.0 small", "moment-1-small": "MOMENT small", "moment-1-base": "MOMENT base",
        "tirex-2": "TiRex-2", "ttm-r2 (mean pad)": "TTM r2, mean padding", "ttm-r2 (zero pad)": "TTM r2, zero padding", "tspulse-r1": "TSPulse",
        "flowstate-r1": "FlowState", "lag-llama": "Lag-Llama", "toto-2.0-4m": "Toto 2.0 4M", "toto-2.0-22m": "Toto 2.0 22M", "timestral-5m": "Timestral 5M",
        "timestral-28m": "Timestral 28M", "t0-alpha": "$t_0$-alpha", "mantis-8m": "Mantis 8M", "timer-84m": "Timer 84M", "sundial-128m": "Sundial 128M",
        "time-moe-50m (z-scored, as documented)": "Time-MoE 50M, $z$-scored input", "time-moe-50m (raw input)": "Time-MoE 50M, raw input",
        "z-scored window (no model)": "$z$-scored window (no model)", "raw window (no model)": "Raw window (no model)"}
SEEN = {"chronos-bolt-tiny", "mantis-8m", "toto-2.0-4m", "chronos-3-tiny", "moirai-2.0-small", "lag-llama"}   # bias seen before the placebo design
INVARIANT = 1e-3                                        # relative change of the embedding


def load():
    s = pd.read_csv("explore/fm_sweep/results/sweep.csv")
    s["shift"], s["scale"] = s[["shift +1", "shift +10", "shift +100"]].max(axis=1), s[["scale x0.1", "scale x10", "scale x100"]].max(axis=1)
    w = s.groupby("model")[["shift", "scale"]].max()    # both datasets must agree
    s = s[s.data == "x5"].set_index("model")
    w["r2"] = s[["R2 level ridge", "R2 level boosted"]].max(axis=1)
    b = pd.read_csv("explore/fm_sweep/results/bias.csv")
    b = b[(b.estimator == "aipw") & b.arm.isin(["instance", "instance+stats"])]
    p = pd.read_csv("results/x5_placebo.csv")
    return w, b, p


def main():
    w, b, p = load()
    w["keeps"] = ["both" if a and c else "shift only" if a else "scale only" if c else "neither"
                  for a, c in zip(w["shift"] > INVARIANT, w["scale"] > INVARIANT)]
    rows, pts = [], []
    m = b[b.arm == "instance"].groupby("model").bias.mean()
    for k in sorted(NAME, key=lambda k: (k.endswith("(no model)"), -m.get(k, 0))):
        if k not in w.index or k not in m.index or k not in set(p.model):
            print("missing", k)
            continue
        g, q = b[b.model == k], p[p.model == k]
        assert len(q) == 10 and (g.groupby("arm").size() == 10).all(), k
        rows.append([NAME[k], w.keeps[k], f"{w.r2[k]:.2f}", cell(g[g.arm == "instance"].bias * 100, 2), cell(q.predicted * 100, 2), cell(q.predicted_score * 100, 2),
                     cell(g[g.arm == "instance+stats"].bias * 100, 2)])
        pts.append(dict(model=k, keeps=w.keeps[k], r2=w.r2[k], actual=q.bias.mean() * 100, study=g[g.arm == "instance"].bias.mean() * 100,
                        predicted=q.predicted.mean() * 100, score=q.predicted_score.mean() * 100, stats=g[g.arm == "instance+stats"].bias.mean() * 100,
                        ci=ci(q.bias * 100), unseen=k not in SEEN and "no model" not in k))
    write("models.tex", " & Responds & $R^2$ of & Bias, & \\multicolumn{2}{c}{Predicted by placebo} & Bias with \\\\\n"
          "Embedding & to & level & embedding only & level & expected outcome & statistics", rows, "llrrrrr")
    t = pd.DataFrame(pts)
    t.to_csv("results/table_models.csv", index=False)
    print(t.round(2).to_string())
    real = t[~t.model.str.contains("no model")]
    print("models", len(real), real.keeps.value_counts().to_dict())
    for lab, d in (("unseen", real[real.unseen]), ("all", real)):
        for c in ("predicted", "score"):
            print(f"{lab:7s}{c:10s} n={len(d)} r={d.actual.corr(d[c]):.3f} rank r={d.actual.corr(d[c], method='spearman'):.3f} "
                  f"mean abs error={(d.actual - d[c]).abs().mean():.2f} max={(d.actual - d[c]).abs().max():.2f}")
        print(f"{lab:7s}R2 of level against bias: rank r={d.actual.corr(d.r2, method='spearman'):.3f}")

    ink, soft = "#191919", "#666666"
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    hi = max(real[["actual", "predicted", "score"]].max()) * 1.08
    ax.plot([0, hi], [0, hi], color="#b8b8b8", lw=1, zorder=1)
    ax.text(hi * .97, hi * .93, "predicted = actual", color=soft, fontsize=8, ha="right", va="top", rotation=45, rotation_mode="anchor")
    for lab, d, c, mk in (("ignores level and scale", real[real.keeps == "neither"], "#257de0", "o"), ("responds to level or scale", real[real.keeps != "neither"], "#f47230", "D")):
        ax.scatter(d.score, d.actual, s=52, color=c, marker=mk, edgecolor="white", linewidth=1.2, label=lab, zorder=3)
    ax.set(xlim=(min(0, real.score.min()) - .15, hi), ylim=(min(0, real.actual.min()) - .15, hi))
    ax.set_xlabel("bias predicted by the placebo check (points)", color=ink)
    ax.set_ylabel("actual bias (points)", color=ink)
    ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=ink)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#b8b8b8")
    ax.tick_params(colors=soft, labelsize=8)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig("results/fig_models.png", dpi=200)


if __name__ == "__main__":
    main()
